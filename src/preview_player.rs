use crate::ytdlp::PreviewStreamUrls;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const PREVIEW_W: usize = 480;
pub const PREVIEW_H: usize = 270;
pub const PORTRAIT_PREVIEW_W: usize = 270;
pub const PORTRAIT_PREVIEW_H: usize = 480;
const PREVIEW_FPS: f64 = 24.0;
const AUDIO_SAMPLE_RATE: u32 = 44_100;
const AUDIO_CHANNELS: u16 = 2;
const AUDIO_BITS: u16 = 16;
const AUDIO_BUF_COUNT: usize = 8;
const AUDIO_CHUNK_BYTES: usize = 16_384;

#[derive(Debug, Clone)]
pub struct PreviewStartOptions {
    pub width: usize,
    pub height: usize,
    pub vf_prefix: Option<String>,
    pub work_dir: Option<PathBuf>,
}

impl PreviewStartOptions {
    pub fn landscape() -> Self {
        Self {
            width: PREVIEW_W,
            height: PREVIEW_H,
            vf_prefix: None,
            work_dir: None,
        }
    }

    pub fn portrait() -> Self {
        Self {
            width: PORTRAIT_PREVIEW_W,
            height: PORTRAIT_PREVIEW_H,
            vf_prefix: None,
            work_dir: None,
        }
    }

    pub fn for_aspect(is_vertical: bool, vf_prefix: Option<String>, work_dir: Option<PathBuf>) -> Self {
        let mut opt = if is_vertical {
            Self::portrait()
        } else {
            Self::landscape()
        };
        opt.vf_prefix = vf_prefix;
        opt.work_dir = work_dir;
        opt
    }

    pub fn frame_bytes(&self) -> usize {
        self.width.max(16) * self.height.max(16) * 4
    }
}

#[derive(Debug, Clone)]
pub enum PreviewMediaSource {
    LocalFile(PathBuf),
    Stream(PreviewStreamUrls),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaybackState {
    Idle,
    Buffering,
    Playing,
    Paused,
    Ended,
    Error(String),
}

#[derive(Debug, Clone)]
pub struct PreviewSnapshot {
    pub state: PlaybackState,
    pub end_sec: f64,
    pub position_sec: f64,
}

impl Default for PreviewSnapshot {
    fn default() -> Self {
        Self {
            state: PlaybackState::Idle,
            end_sec: 0.0,
            position_sec: 0.0,
        }
    }
}

struct SharedPlaybackState {
    state: Mutex<PlaybackState>,
    position_bits: AtomicU64,
    frame_seq: AtomicU64,
    latest_frame: Mutex<Vec<u8>>,
    muted: AtomicBool,
    stop: AtomicBool,
    video_child: Mutex<Option<Child>>,
    audio_child: Mutex<Option<Child>>,
}

impl SharedPlaybackState {
    fn new(muted: bool, origin_sec: f64) -> Self {
        Self {
            state: Mutex::new(PlaybackState::Buffering),
            position_bits: AtomicU64::new(origin_sec.to_bits()),
            frame_seq: AtomicU64::new(0),
            latest_frame: Mutex::new(Vec::new()),
            muted: AtomicBool::new(muted),
            stop: AtomicBool::new(false),
            video_child: Mutex::new(None),
            audio_child: Mutex::new(None),
        }
    }

    fn set_state(&self, new_state: PlaybackState) {
        if let Ok(mut guard) = self.state.lock() {
            *guard = new_state;
        }
    }

    fn position(&self) -> f64 {
        f64::from_bits(self.position_bits.load(Ordering::Relaxed))
    }

    fn set_position(&self, sec: f64) {
        self.position_bits.store(sec.to_bits(), Ordering::Relaxed);
    }

    fn take_child(slot: &Mutex<Option<Child>>) -> Option<Child> {
        slot.lock().ok().and_then(|mut guard| guard.take())
    }

    fn kill_children(&self) {
        for slot in [&self.video_child, &self.audio_child] {
            if let Some(mut child) = Self::take_child(slot) {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

#[derive(Default)]
struct SyncInner {
    video_ready: bool,
    audio_ready: bool,
    audio_absent: bool,
    paused: bool,
    started: bool,
    stopped: bool,
    base_instant: Option<Instant>,
    accumulated_play_sec: f64,
}

struct SyncClock {
    mu: Mutex<SyncInner>,
    cv: Condvar,
}

impl SyncClock {
    fn new() -> Self {
        Self {
            mu: Mutex::new(SyncInner::default()),
            cv: Condvar::new(),
        }
    }

    fn mark_video_ready_and_wait(&self) -> bool {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.video_ready = true;
        self.maybe_start(&mut st);
        while !st.stopped && !st.started {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        !st.stopped
    }

    fn mark_audio_ready_and_wait(&self) -> bool {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.audio_ready = true;
        self.maybe_start(&mut st);
        while !st.stopped && !st.started {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        !st.stopped
    }

    fn mark_audio_absent(&self) {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.audio_absent = true;
        self.maybe_start(&mut st);
    }

    fn maybe_start(&self, st: &mut SyncInner) {
        if !st.started && st.video_ready && (st.audio_ready || st.audio_absent) {
            st.started = true;
            if !st.paused {
                st.base_instant = Some(Instant::now());
            }
            self.cv.notify_all();
        }
    }

    fn set_paused(&self, pause: bool) -> bool {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        if st.stopped || st.paused == pause {
            return st.paused;
        }
        if pause {
            if let Some(t) = st.base_instant.take() {
                st.accumulated_play_sec += t.elapsed().as_secs_f64();
            }
            st.paused = true;
        } else {
            st.paused = false;
            if st.started {
                st.base_instant = Some(Instant::now());
            }
        }
        self.cv.notify_all();
        st.paused
    }

    fn stop(&self) {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.stopped = true;
        self.cv.notify_all();
    }

    fn wait_while_paused(&self) -> bool {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while !st.stopped && st.paused {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        !st.stopped
    }

    fn elapsed_play_sec(&self) -> f64 {
        let st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        let active = if st.paused {
            0.0
        } else {
            st.base_instant
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0)
        };
        st.accumulated_play_sec + active
    }

    fn is_paused(&self) -> bool {
        self.mu.lock().map(|s| s.paused).unwrap_or(false)
    }
}

struct ActiveSession {
    id: u64,
    end_sec: f64,
    frame_w: usize,
    frame_h: usize,
    shared: Arc<SharedPlaybackState>,
    sync: Arc<SyncClock>,
}

pub struct PreviewPlayer {
    session: Option<ActiveSession>,
    next_id: u64,
}

impl Default for PreviewPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl PreviewPlayer {
    pub fn new() -> Self {
        Self {
            session: None,
            next_id: 1,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        ffmpeg_path: PathBuf,
        source: PreviewMediaSource,
        start_sec: f64,
        end_sec: f64,
        seek_to_sec: f64,
        muted: bool,
        ctx: egui::Context,
    ) {
        self.start_with_options(
            ffmpeg_path,
            source,
            start_sec,
            end_sec,
            seek_to_sec,
            muted,
            PreviewStartOptions::landscape(),
            ctx,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_with_options(
        &mut self,
        ffmpeg_path: PathBuf,
        source: PreviewMediaSource,
        start_sec: f64,
        end_sec: f64,
        seek_to_sec: f64,
        muted: bool,
        mut options: PreviewStartOptions,
        ctx: egui::Context,
    ) {
        self.stop();

        options.width = options.width.max(16);
        options.height = options.height.max(16);

        let range_start = start_sec.max(0.0);
        let range_end = end_sec.max(range_start + 0.5);
        let origin_sec = seek_to_sec.clamp(range_start, (range_end - 0.2).max(range_start));
        let play_dur = (range_end - origin_sec).max(0.5);

        let id = self.next_id;
        self.next_id += 1;

        let shared = Arc::new(SharedPlaybackState::new(muted, origin_sec));
        let sync = Arc::new(SyncClock::new());

        let (video_url, audio_url, ua, is_stream) = match &source {
            PreviewMediaSource::LocalFile(p) => {
                let s = p.to_string_lossy().to_string();
                (s.clone(), s, None, false)
            }
            PreviewMediaSource::Stream(urls) => (
                urls.video_url.clone(),
                urls.audio_url
                    .as_ref()
                    .unwrap_or(&urls.video_url)
                    .clone(),
                urls.user_agent.clone(),
                true,
            ),
        };

        let frame_w = options.width;
        let frame_h = options.height;

        // Video decoder thread
        {
            let ff = ffmpeg_path.clone();
            let shared = Arc::clone(&shared);
            let sync = Arc::clone(&sync);
            let ctx = ctx.clone();
            let ua = ua.clone();
            thread::spawn(move || {
                run_video_thread(
                    ff,
                    &video_url,
                    is_stream,
                    ua.as_deref(),
                    origin_sec,
                    play_dur,
                    range_end,
                    options,
                    shared,
                    sync,
                    ctx,
                );
            });
        }

        // Audio decoder thread
        {
            let ff = ffmpeg_path;
            let shared = Arc::clone(&shared);
            let sync = Arc::clone(&sync);
            thread::spawn(move || {
                run_audio_thread(
                    ff,
                    &audio_url,
                    is_stream,
                    ua.as_deref(),
                    origin_sec,
                    play_dur,
                    shared,
                    sync,
                );
            });
        }

        self.session = Some(ActiveSession {
            id,
            end_sec: range_end,
            frame_w,
            frame_h,
            shared,
            sync,
        });
        ctx.request_repaint();
    }

    pub fn pause(&self) {
        if let Some(sess) = &self.session {
            if sess.sync.set_paused(true) {
                let cur = sess.shared.state.lock().map(|g| g.clone()).unwrap_or(PlaybackState::Idle);
                if matches!(cur, PlaybackState::Playing) {
                    sess.shared.set_state(PlaybackState::Paused);
                }
            }
        }
    }

    pub fn resume(&self) {
        if let Some(sess) = &self.session {
            if !sess.sync.set_paused(false) {
                let cur = sess.shared.state.lock().map(|g| g.clone()).unwrap_or(PlaybackState::Idle);
                if matches!(cur, PlaybackState::Paused) {
                    sess.shared.set_state(PlaybackState::Playing);
                }
            }
        }
    }

    pub fn set_muted(&self, muted: bool) {
        if let Some(sess) = &self.session {
            sess.shared.muted.store(muted, Ordering::Relaxed);
        }
    }

    pub fn stop(&mut self) {
        if let Some(sess) = self.session.take() {
            let _ = sess.id;
            sess.shared.stop.store(true, Ordering::SeqCst);
            sess.sync.stop();
            sess.shared.set_state(PlaybackState::Idle);
            let shared = Arc::clone(&sess.shared);
            thread::spawn(move || {
                shared.kill_children();
            });
        }
    }

    pub fn snapshot(&self) -> PreviewSnapshot {
        let Some(sess) = &self.session else {
            return PreviewSnapshot::default();
        };
        let state = sess
            .shared
            .state
            .lock()
            .map(|g| g.clone())
            .unwrap_or(PlaybackState::Idle);
        PreviewSnapshot {
            state,
            end_sec: sess.end_sec,
            position_sec: sess.shared.position(),
        }
    }

    pub fn take_frame_if_newer(&self, last_seq: u64) -> Option<(u64, Vec<u8>)> {
        let (seq, frame, _) = self.take_frame_with_dims_if_newer(last_seq)?;
        Some((seq, frame))
    }

    pub fn take_frame_with_dims_if_newer(
        &self,
        last_seq: u64,
    ) -> Option<(u64, Vec<u8>, [usize; 2])> {
        let sess = self.session.as_ref()?;
        let cur_seq = sess.shared.frame_seq.load(Ordering::Acquire);
        if cur_seq == 0 || cur_seq == last_seq {
            return None;
        }
        let expected_bytes = sess.frame_w * sess.frame_h * 4;
        let frame = sess.shared.latest_frame.lock().ok()?.clone();
        if frame.len() == expected_bytes {
            Some((cur_seq, frame, [sess.frame_w, sess.frame_h]))
        } else {
            None
        }
    }

    pub fn is_active(&self) -> bool {
        let snap = self.snapshot();
        matches!(
            snap.state,
            PlaybackState::Buffering | PlaybackState::Playing | PlaybackState::Paused
        )
    }
}

impl Drop for PreviewPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewFfmpegKind {
    VideoRgba,
    AudioS16Le,
}

/// Builds FFmpeg CLI arguments for fast clip preview decoding (muxed/DASH stream or local file).
pub fn build_preview_ffmpeg_args(
    input_target: &str,
    is_remote_stream: bool,
    user_agent: Option<&str>,
    origin_sec: f64,
    play_dur: f64,
    kind: PreviewFfmpegKind,
) -> Vec<String> {
    build_preview_ffmpeg_args_with_options(
        input_target,
        is_remote_stream,
        user_agent,
        origin_sec,
        play_dur,
        kind,
        &PreviewStartOptions::landscape(),
    )
}

/// Builds FFmpeg CLI arguments with custom output width/height and optional framing video filter.
pub fn build_preview_ffmpeg_args_with_options(
    input_target: &str,
    is_remote_stream: bool,
    user_agent: Option<&str>,
    origin_sec: f64,
    play_dur: f64,
    kind: PreviewFfmpegKind,
    options: &PreviewStartOptions,
) -> Vec<String> {
    let mut args = vec!["-hide_banner".to_string(), "-loglevel".to_string(), "error".to_string()];

    if is_remote_stream {
        args.extend([
            "-reconnect".to_string(),
            "1".to_string(),
            "-reconnect_streamed".to_string(),
            "1".to_string(),
            "-reconnect_on_network_error".to_string(),
            "1".to_string(),
            "-reconnect_delay_max".to_string(),
            "2".to_string(),
            "-reconnect_max_retries".to_string(),
            "2".to_string(),
        ]);
        if let Some(ua) = user_agent.filter(|s| !s.trim().is_empty()) {
            args.push("-user_agent".to_string());
            args.push(ua.to_string());
        }
    }

    args.extend([
        "-ss".to_string(),
        format!("{:.3}", origin_sec.max(0.0)),
        "-i".to_string(),
        input_target.to_string(),
        "-t".to_string(),
        format!("{:.3}", play_dur.max(0.2)),
    ]);

    match kind {
        PreviewFfmpegKind::VideoRgba => {
            let w = options.width.max(16);
            let h = options.height.max(16);
            let scale_pad = format!(
                "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black"
            );
            let vf = match options.vf_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(prefix) => format!("{prefix},{scale_pad}"),
                None => scale_pad,
            };
            args.extend([
                "-an".to_string(),
                "-vf".to_string(),
                vf,
                "-r".to_string(),
                format!("{PREVIEW_FPS:.0}"),
                "-f".to_string(),
                "rawvideo".to_string(),
                "-pix_fmt".to_string(),
                "rgba".to_string(),
                "pipe:1".to_string(),
            ]);
        }
        PreviewFfmpegKind::AudioS16Le => {
            args.extend([
                "-vn".to_string(),
                "-f".to_string(),
                "s16le".to_string(),
                "-ar".to_string(),
                AUDIO_SAMPLE_RATE.to_string(),
                "-ac".to_string(),
                AUDIO_CHANNELS.to_string(),
                "pipe:1".to_string(),
            ]);
        }
    }

    args
}

#[allow(clippy::too_many_arguments)]
fn run_video_thread(
    ffmpeg_path: PathBuf,
    input_target: &str,
    is_stream: bool,
    user_agent: Option<&str>,
    origin_sec: f64,
    play_dur: f64,
    range_end: f64,
    options: PreviewStartOptions,
    shared: Arc<SharedPlaybackState>,
    sync: Arc<SyncClock>,
    ctx: egui::Context,
) {
    let args = build_preview_ffmpeg_args_with_options(
        input_target,
        is_stream,
        user_agent,
        origin_sec,
        play_dur,
        PreviewFfmpegKind::VideoRgba,
        &options,
    );

    let mut cmd = Command::new(&ffmpeg_path);
    cmd.args(&args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(ref wd) = options.work_dir {
        if wd.is_dir() {
            cmd.current_dir(wd);
        }
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            sync.stop();
            shared.set_state(PlaybackState::Error(format!(
                "Gagal menjalankan FFmpeg preview: {e}"
            )));
            ctx.request_repaint();
            return;
        }
    };

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        sync.stop();
        shared.set_state(PlaybackState::Error("Gagal membuka pipe video preview.".to_string()));
        ctx.request_repaint();
        return;
    };
    let mut stderr_pipe = child.stderr.take();

    if let Ok(mut guard) = shared.video_child.lock() {
        *guard = Some(child);
    }

    let mut frame_buf = vec![0u8; options.frame_bytes()];
    if !read_exact_or_stop(&mut stdout, &mut frame_buf, &shared.stop) {
        drop(stdout);
        sync.stop();
        if shared.stop.load(Ordering::Relaxed) {
            drop(stderr_pipe);
            if let Some(mut c) = SharedPlaybackState::take_child(&shared.video_child) {
                let _ = c.kill();
                let _ = c.wait();
            }
        } else {
            let stderr_text = read_stderr_after_exit(&shared.video_child, &mut stderr_pipe);
            shared.set_state(PlaybackState::Error(format_preview_error(
                &stderr_text,
                is_stream,
            )));
            ctx.request_repaint();
        }
        return;
    }

    // Store first frame right away so even while paused/buffering it displays cleanly
    if let Ok(mut latest) = shared.latest_frame.lock() {
        *latest = frame_buf.clone();
    }
    shared.frame_seq.fetch_add(1, Ordering::Release);
    ctx.request_repaint();

    if !sync.mark_video_ready_and_wait() || shared.stop.load(Ordering::Relaxed) {
        drop(stdout);
        drop(stderr_pipe);
        if let Some(mut c) = SharedPlaybackState::take_child(&shared.video_child) {
            let _ = c.kill();
            let _ = c.wait();
        }
        return;
    }

    shared.set_state(if sync.is_paused() {
        PlaybackState::Paused
    } else {
        PlaybackState::Playing
    });
    ctx.request_repaint();

    let mut frame_idx: u64 = 0;
    loop {
        if shared.stop.load(Ordering::Relaxed) || !sync.wait_while_paused() {
            break;
        }

        let pts = (frame_idx as f64) / PREVIEW_FPS;
        let elapsed = sync.elapsed_play_sec();

        if elapsed + 0.002 < pts {
            let mut remain = pts - elapsed;
            while remain > 0.002 {
                if shared.stop.load(Ordering::Relaxed) || !sync.wait_while_paused() {
                    break;
                }
                let step = remain.min(0.015);
                thread::sleep(Duration::from_secs_f64(step));
                remain = pts - sync.elapsed_play_sec();
            }
            if shared.stop.load(Ordering::Relaxed) {
                break;
            }
        }

        let cur_elapsed = sync.elapsed_play_sec();
        if cur_elapsed <= pts + 0.12 {
            if let Ok(mut latest) = shared.latest_frame.lock() {
                *latest = frame_buf.clone();
            }
            shared.frame_seq.fetch_add(1, Ordering::Release);
            shared.set_position((origin_sec + cur_elapsed).min(range_end));
            ctx.request_repaint();
        }

        frame_idx += 1;
        if !read_exact_or_stop(&mut stdout, &mut frame_buf, &shared.stop) {
            break;
        }
    }

    // Close pipes BEFORE waiting on child, and never hold mutex across kill/wait
    drop(stdout);
    drop(stderr_pipe);
    if let Some(mut c) = SharedPlaybackState::take_child(&shared.video_child) {
        if shared.stop.load(Ordering::Relaxed) {
            let _ = c.kill();
        }
        let _ = c.wait();
    }
    if !shared.stop.load(Ordering::Relaxed) {
        shared.set_position(range_end);
        shared.set_state(PlaybackState::Ended);
        ctx.request_repaint();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_audio_thread(
    ffmpeg_path: PathBuf,
    input_target: &str,
    is_stream: bool,
    user_agent: Option<&str>,
    origin_sec: f64,
    play_dur: f64,
    shared: Arc<SharedPlaybackState>,
    sync: Arc<SyncClock>,
) {
    let args = build_preview_ffmpeg_args(
        input_target,
        is_stream,
        user_agent,
        origin_sec,
        play_dur,
        PreviewFfmpegKind::AudioS16Le,
    );

    let mut cmd = Command::new(&ffmpeg_path);
    cmd.args(&args).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => {
            sync.mark_audio_absent();
            return;
        }
    };

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        sync.mark_audio_absent();
        return;
    };

    if let Ok(mut guard) = shared.audio_child.lock() {
        *guard = Some(child);
    }

    let mut chunk = vec![0u8; AUDIO_CHUNK_BYTES];
    let first_n = read_up_to_or_stop(&mut stdout, &mut chunk, &shared.stop);
    if first_n == 0 || shared.stop.load(Ordering::Relaxed) {
        drop(stdout);
        if let Some(mut c) = SharedPlaybackState::take_child(&shared.audio_child) {
            let _ = c.kill();
            let _ = c.wait();
        }
        sync.mark_audio_absent();
        return;
    }

    let mut audio_out = match WinmmOutput::open(AUDIO_SAMPLE_RATE, AUDIO_CHANNELS, AUDIO_BITS) {
        Ok(out) => out,
        Err(_) => {
            drop(stdout);
            if let Some(mut c) = SharedPlaybackState::take_child(&shared.audio_child) {
                let _ = c.kill();
                let _ = c.wait();
            }
            sync.mark_audio_absent();
            return;
        }
    };

    if !sync.mark_audio_ready_and_wait() || shared.stop.load(Ordering::Relaxed) {
        drop(audio_out);
        drop(stdout);
        if let Some(mut c) = SharedPlaybackState::take_child(&shared.audio_child) {
            let _ = c.kill();
            let _ = c.wait();
        }
        return;
    }

    let mut was_paused = false;
    let mut pending_len = first_n;

    loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }

        let paused_now = sync.is_paused();
        if paused_now != was_paused {
            if paused_now {
                audio_out.pause();
            } else {
                audio_out.restart();
            }
            was_paused = paused_now;
        }
        if paused_now {
            if !sync.wait_while_paused() {
                break;
            }
            audio_out.restart();
            was_paused = false;
        }

        if pending_len > 0 {
            let muted = shared.muted.load(Ordering::Relaxed);
            if muted {
                chunk[..pending_len].fill(0);
            }
            audio_out.write_blocking(&chunk[..pending_len], &shared.stop, &sync);
        }

        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        pending_len = read_up_to_or_stop(&mut stdout, &mut chunk, &shared.stop);
        if pending_len == 0 {
            break;
        }
    }

    if !shared.stop.load(Ordering::Relaxed) {
        audio_out.drain_blocking(&shared.stop, &sync);
    }

    drop(audio_out);
    drop(stdout);
    if let Some(mut c) = SharedPlaybackState::take_child(&shared.audio_child) {
        if shared.stop.load(Ordering::Relaxed) {
            let _ = c.kill();
        }
        let _ = c.wait();
    }
}

fn read_exact_or_stop<R: Read>(reader: &mut R, buf: &mut [u8], stop: &AtomicBool) -> bool {
    let mut off = 0;
    while off < buf.len() {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        match reader.read(&mut buf[off..]) {
            Ok(0) => return false,
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}

fn read_up_to_or_stop<R: Read>(reader: &mut R, buf: &mut [u8], stop: &AtomicBool) -> usize {
    let mut off = 0;
    while off < buf.len() {
        if stop.load(Ordering::Relaxed) {
            return off;
        }
        match reader.read(&mut buf[off..]) {
            Ok(0) => break,
            Ok(n) => {
                off += n;
                if off >= 4096 && off % (AUDIO_CHANNELS as usize * 2) == 0 {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    off
}

fn read_stderr_after_exit(
    child_slot: &Mutex<Option<Child>>,
    stderr_pipe: &mut Option<std::process::ChildStderr>,
) -> String {
    if let Some(mut c) = SharedPlaybackState::take_child(child_slot) {
        let _ = c.wait();
    }
    let mut txt = String::new();
    if let Some(mut err) = stderr_pipe.take() {
        let _ = err.read_to_string(&mut txt);
    }
    txt
}

fn format_preview_error(stderr_text: &str, is_stream: bool) -> String {
    let lower = stderr_text.to_ascii_lowercase();
    if is_stream
        && (lower.contains("403")
            || lower.contains("404")
            || lower.contains("timed out")
            || lower.contains("http error"))
    {
        return "Preview gagal dimuat (link stream mungkin kedaluwarsa, klik Cek Video lagi)."
            .to_string();
    }
    let first_line = stderr_text
        .lines()
        .find(|l| !l.trim().is_empty())
        .map(str::trim)
        .unwrap_or("Tidak ada frame yang bisa diputar.");
    format!("Preview gagal: {first_line}")
}

#[cfg(windows)]
mod winmm_audio {
    use super::{SyncClock, AUDIO_BUF_COUNT, AUDIO_CHUNK_BYTES};
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::Duration;

    type HWaveOut = *mut c_void;
    type MmResult = u32;

    const MMSYSERR_NOERROR: MmResult = 0;
    const WAVE_MAPPER: u32 = u32::MAX;
    const WAVE_FORMAT_PCM: u16 = 1;
    const WHDR_DONE: u32 = 0x0000_0001;
    const WHDR_PREPARED: u32 = 0x0000_0002;

    #[repr(C, packed)]
    pub(crate) struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    pub(crate) struct WaveHdr {
        lp_data: *mut u8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut WaveHdr,
        reserved: usize,
    }

    #[link(name = "winmm")]
    extern "system" {
        fn waveOutOpen(
            phwo: *mut HWaveOut,
            u_device_id: u32,
            pwfx: *const WaveFormatEx,
            dw_callback: usize,
            dw_instance: usize,
            fdw_open: u32,
        ) -> MmResult;
        fn waveOutClose(hwo: HWaveOut) -> MmResult;
        fn waveOutPrepareHeader(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
        fn waveOutUnprepareHeader(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
        fn waveOutWrite(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
        fn waveOutPause(hwo: HWaveOut) -> MmResult;
        fn waveOutRestart(hwo: HWaveOut) -> MmResult;
        fn waveOutReset(hwo: HWaveOut) -> MmResult;
    }

    struct AudioSlot {
        hdr: Box<WaveHdr>,
        buf: Vec<u8>,
        in_flight: bool,
    }

    pub(super) struct WinmmOutput {
        hwo: HWaveOut,
        slots: Vec<AudioSlot>,
    }

    impl WinmmOutput {
        pub(super) fn open(sample_rate: u32, channels: u16, bits: u16) -> Result<Self, MmResult> {
            let block_align = channels * (bits / 8);
            let avg_bytes = sample_rate * (block_align as u32);
            let wfx = WaveFormatEx {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: channels,
                n_samples_per_sec: sample_rate,
                n_avg_bytes_per_sec: avg_bytes,
                n_block_align: block_align,
                w_bits_per_sample: bits,
                cb_size: 0,
            };
            let mut hwo: HWaveOut = null_mut();
            let res = unsafe { waveOutOpen(&mut hwo, WAVE_MAPPER, &wfx, 0, 0, 0) };
            if res != MMSYSERR_NOERROR || hwo.is_null() {
                return Err(res);
            }

            let mut slots = Vec::with_capacity(AUDIO_BUF_COUNT);
            for _ in 0..AUDIO_BUF_COUNT {
                let mut buf = vec![0u8; AUDIO_CHUNK_BYTES];
                let lp_data = buf.as_mut_ptr();
                let hdr = Box::new(WaveHdr {
                    lp_data,
                    dw_buffer_length: 0,
                    dw_bytes_recorded: 0,
                    dw_user: 0,
                    dw_flags: 0,
                    dw_loops: 0,
                    lp_next: null_mut(),
                    reserved: 0,
                });
                slots.push(AudioSlot {
                    hdr,
                    buf,
                    in_flight: false,
                });
            }

            Ok(Self { hwo, slots })
        }

        pub(super) fn pause(&mut self) {
            unsafe {
                let _ = waveOutPause(self.hwo);
            }
        }

        pub(super) fn restart(&mut self) {
            unsafe {
                let _ = waveOutRestart(self.hwo);
            }
        }

        pub(super) fn write_blocking(&mut self, data: &[u8], stop: &AtomicBool, sync: &SyncClock) {
            if data.is_empty() {
                return;
            }
            let len = data.len().min(AUDIO_CHUNK_BYTES);
            loop {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                if sync.is_paused() {
                    self.pause();
                    if !sync.wait_while_paused() {
                        return;
                    }
                    self.restart();
                }

                // Reclaim finished slots
                for slot in &mut self.slots {
                    if slot.in_flight && (slot.hdr.dw_flags & WHDR_DONE) != 0 {
                        unsafe {
                            let _ = waveOutUnprepareHeader(
                                self.hwo,
                                slot.hdr.as_mut(),
                                size_of::<WaveHdr>() as u32,
                            );
                        }
                        slot.in_flight = false;
                    }
                }

                if let Some(slot) = self.slots.iter_mut().find(|s| !s.in_flight) {
                    slot.buf[..len].copy_from_slice(&data[..len]);
                    slot.hdr.lp_data = slot.buf.as_mut_ptr();
                    slot.hdr.dw_buffer_length = len as u32;
                    slot.hdr.dw_flags = 0;

                    let hdr_ptr: *mut WaveHdr = slot.hdr.as_mut();
                    let prep = unsafe {
                        waveOutPrepareHeader(self.hwo, hdr_ptr, size_of::<WaveHdr>() as u32)
                    };
                    if prep != MMSYSERR_NOERROR {
                        return;
                    }
                    let wr = unsafe { waveOutWrite(self.hwo, hdr_ptr, size_of::<WaveHdr>() as u32) };
                    if wr == MMSYSERR_NOERROR {
                        slot.in_flight = true;
                    } else {
                        unsafe {
                            let _ = waveOutUnprepareHeader(
                                self.hwo,
                                hdr_ptr,
                                size_of::<WaveHdr>() as u32,
                            );
                        }
                    }
                    return;
                }

                thread::sleep(Duration::from_millis(8));
            }
        }

        pub(super) fn drain_blocking(&mut self, stop: &AtomicBool, sync: &SyncClock) {
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if sync.is_paused() {
                    self.pause();
                    if !sync.wait_while_paused() {
                        break;
                    }
                    self.restart();
                }
                let mut any_pending = false;
                for slot in &mut self.slots {
                    if slot.in_flight {
                        if (slot.hdr.dw_flags & WHDR_DONE) != 0 {
                            unsafe {
                                let _ = waveOutUnprepareHeader(
                                    self.hwo,
                                    slot.hdr.as_mut(),
                                    size_of::<WaveHdr>() as u32,
                                );
                            }
                            slot.in_flight = false;
                        } else {
                            any_pending = true;
                        }
                    }
                }
                if !any_pending {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }

    impl Drop for WinmmOutput {
        fn drop(&mut self) {
            unsafe {
                let _ = waveOutReset(self.hwo);
                for slot in &mut self.slots {
                    if slot.in_flight || (slot.hdr.dw_flags & WHDR_PREPARED) != 0 {
                        let _ = waveOutUnprepareHeader(
                            self.hwo,
                            slot.hdr.as_mut(),
                            size_of::<WaveHdr>() as u32,
                        );
                        slot.in_flight = false;
                    }
                }
                let _ = waveOutClose(self.hwo);
            }
        }
    }
}

#[cfg(not(windows))]
mod winmm_audio {
    use super::SyncClock;
    use std::sync::atomic::AtomicBool;

    pub(super) struct WinmmOutput;

    impl WinmmOutput {
        pub(super) fn open(_sample_rate: u32, _channels: u16, _bits: u16) -> Result<Self, u32> {
            Err(1)
        }
        pub(super) fn pause(&mut self) {}
        pub(super) fn restart(&mut self) {}
        pub(super) fn write_blocking(&mut self, _data: &[u8], _stop: &AtomicBool, _sync: &SyncClock) {}
        pub(super) fn drain_blocking(&mut self, _stop: &AtomicBool, _sync: &SyncClock) {}
    }
}

use winmm_audio::WinmmOutput;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn test_winmm_struct_sizes() {
        assert_eq!(std::mem::size_of::<winmm_audio::WaveFormatEx>(), 18);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<winmm_audio::WaveHdr>(), 48);
    }

    #[test]
    fn test_build_preview_ffmpeg_args_local_vs_stream() {
        let local_args = build_preview_ffmpeg_args(
            r"C:\Videos\clip.mp4",
            false,
            None,
            12.5,
            30.0,
            PreviewFfmpegKind::VideoRgba,
        );
        assert!(!local_args.contains(&"-reconnect".to_string()));
        let ss_pos = local_args.iter().position(|a| a == "-ss").unwrap();
        let i_pos = local_args.iter().position(|a| a == "-i").unwrap();
        let t_pos = local_args.iter().position(|a| a == "-t").unwrap();
        assert!(ss_pos < i_pos && i_pos < t_pos);
        assert!(local_args.contains(&"rawvideo".to_string()));
        assert!(local_args.contains(&"rgba".to_string()));

        let stream_args = build_preview_ffmpeg_args(
            "https://example.com/stream.mp4",
            true,
            Some("Mozilla/5.0"),
            65.0,
            25.0,
            PreviewFfmpegKind::AudioS16Le,
        );
        assert!(stream_args.contains(&"-reconnect".to_string()));
        assert!(stream_args.windows(2).any(|w| w[0] == "-user_agent" && w[1] == "Mozilla/5.0"));
        assert!(stream_args.contains(&"s16le".to_string()));
        assert!(stream_args.contains(&"44100".to_string()));
    }

    #[test]
    fn test_stop_is_nonblocking_even_while_paused_with_live_clock() {
        let sync = Arc::new(SyncClock::new());
        let shared = Arc::new(SharedPlaybackState::new(false, 10.0));
        sync.set_paused(true);

        // Simulate worker thread paused inside SyncClock::wait_while_paused()
        let worker_sync = Arc::clone(&sync);
        let worker_shared = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            let _ = worker_sync.mark_video_ready_and_wait();
            let _ = worker_sync.wait_while_paused();
            let _ = SharedPlaybackState::take_child(&worker_shared.video_child);
        });

        let mut player = PreviewPlayer {
            session: Some(ActiveSession {
                id: 1,
                end_sec: 40.0,
                frame_w: PREVIEW_W,
                frame_h: PREVIEW_H,
                shared: Arc::clone(&shared),
                sync: Arc::clone(&sync),
            }),
            next_id: 2,
        };

        let t0 = Instant::now();
        player.stop();
        assert!(t0.elapsed() < Duration::from_millis(50));
        assert!(handle.join().is_ok());
    }

    #[test]
    fn test_portrait_preview_args_with_vf_prefix() {
        let opt = PreviewStartOptions::for_aspect(
            true,
            Some("crop=1080:1920".to_string()),
            None,
        );
        assert_eq!(opt.width, PORTRAIT_PREVIEW_W);
        assert_eq!(opt.height, PORTRAIT_PREVIEW_H);
        assert_eq!(opt.frame_bytes(), PORTRAIT_PREVIEW_W * PORTRAIT_PREVIEW_H * 4);
        let args = build_preview_ffmpeg_args_with_options(
            "clip.mp4",
            false,
            None,
            0.0,
            10.0,
            PreviewFfmpegKind::VideoRgba,
            &opt,
        );
        let vf_pos = args.iter().position(|a| a == "-vf").unwrap();
        assert!(args[vf_pos + 1].starts_with("crop=1080:1920,scale=270:480"));
    }
}
