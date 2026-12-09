use crate::time_utils::format_timestamp;
use crate::tools::{fast_download_http_client, CREATE_NO_WINDOW};
use crate::ytdlp::DownloadEvent;
use futures_util::StreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot, watch};

/// Metadata describing a single direct HTTP(S) media stream extracted by `yt-dlp`.
#[derive(Debug, Clone, Default)]
pub struct DirectStreamSpec {
    pub url: String,
    pub protocol: String,
    pub ext: String,
    pub vcodec: String,
    pub acodec: String,
    pub filesize: Option<u64>,
    pub headers: Vec<(String, String)>,
    pub format_id: Option<String>,
    pub height: Option<u32>,
    pub fps: Option<f64>,
    pub http_chunk_size: Option<u64>,
}

/// Pair of direct video (+ optional separate audio) streams ready for segmented download or direct FFmpeg clipping.
#[derive(Debug, Clone)]
pub struct ResolvedDirectStreams {
    pub video: DirectStreamSpec,
    pub audio: Option<DirectStreamSpec>,
    pub available_at: Option<u64>,
}

/// Single media segment mapped from an ISO-BMFF `sidx` box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SidxSegment {
    pub start_sec: f64,
    pub end_sec: f64,
    pub byte_start: u64,
    pub byte_len: u64,
}

/// Initialization header (`ftyp` + `moov`) and full segment index parsed from an ISO-BMFF `sidx` stream.
#[derive(Debug, Clone)]
pub struct Mp4SidxIndex {
    pub init_bytes: Vec<u8>,
    pub segments: Vec<SidxSegment>,
}

/// Result of parsing an initial byte slice for ISO-BMFF `ftyp`/`moov`/`sidx` headers.
#[derive(Debug)]
pub enum SidxProbeParse {
    Complete(Mp4SidxIndex),
    NeedMoreBytes(u64),
    Unsupported,
}

/// Contiguous remote byte range covering `[start_sec..end_sec]` plus trim offset inside the first segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedByteRange {
    pub byte_start: u64,
    pub byte_end_inclusive: u64,
    pub first_seg_start_sec: f64,
    pub trim_offset_sec: f64,
}

/// Cached `sidx` indexes for a video (+ optional separate audio) pair, reused across all clip parts in one job.
#[derive(Debug, Clone)]
pub struct CachedSidxPair {
    pub video: Mp4SidxIndex,
    pub audio: Option<Mp4SidxIndex>,
}

/// Locally assembled fragmented MP4/M4A segment files ready for instant zero-throttle FFmpeg cut/encode.
#[derive(Debug, Clone)]
pub struct DownloadedClipSegments {
    pub video_path: PathBuf,
    pub audio_path: Option<PathBuf>,
    pub video_trim_offset_sec: f64,
    pub audio_trim_offset_sec: Option<f64>,
}

/// Outcome error for the fast multi-connection downloader, allowing clean fallback to `yt-dlp`.
#[derive(Debug)]
pub enum FastDlError {
    Cancelled,
    Fallback(String),
}

/// Parses the total byte length from an HTTP `Content-Range` header (e.g. `"bytes 0-0/123456"` -> `Some(123456)`).
pub fn parse_content_range_total(header_val: &str) -> Option<u64> {
    let trimmed = header_val.trim();
    let (_, total_str) = trimmed.rsplit_once('/')?;
    let total_str = total_str.trim();
    if total_str == "*" || total_str.is_empty() {
        return None;
    }
    total_str.parse::<u64>().ok().filter(|&n| n > 0)
}

/// Chooses dynamic worker concurrency scaled to stream size and capped at `max_workers`.
pub fn choose_worker_count(total_size: u64, max_workers: usize) -> usize {
    let cap = max_workers.max(1);
    let desired = if total_size < 4 * 1024 * 1024 {
        2
    } else if total_size < 16 * 1024 * 1024 {
        6
    } else {
        cap
    };
    desired.clamp(1, cap)
}

/// Returns Prism-aligned worker limits per stream host (`googlevideo.com` throttles high concurrency per URL).
pub fn max_workers_for_stream(url: &str, is_audio: bool) -> usize {
    if url.contains("googlevideo.com") {
        if is_audio { 2 } else { 4 }
    } else if is_audio {
        4
    } else {
        10
    }
}

/// Parses `yt-dlp`'s per-format `cookies` string (`a=b; Domain=..; Path=/; c=d; ...`) into a `Cookie` header value.
pub fn cookie_header_from_ytdlp(s: &str) -> Option<String> {
    const ATTRS: [&str; 8] = [
        "domain",
        "path",
        "expires",
        "max-age",
        "secure",
        "httponly",
        "samesite",
        "version",
    ];
    let pairs: Vec<String> = s
        .split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .filter_map(|p| {
            let (k, v) = p.split_once('=')?;
            let kt = k.trim();
            if kt.is_empty() || ATTRS.contains(&kt.to_ascii_lowercase().as_str()) {
                return None;
            }
            Some(format!("{kt}={}", v.trim()))
        })
        .collect();
    (!pairs.is_empty()).then(|| pairs.join("; "))
}

/// Parses either ISO-BMFF `ftyp`/`moov`/`sidx` (MP4/M4A) or EBML/Matroska `Cues` (WebM/MKV)
/// from the initial byte slice of a progressive HTTP(S) DASH stream.
pub fn parse_media_index_probe(buf: &[u8], file_size: Option<u64>) -> SidxProbeParse {
    if buf.len() >= 8 && &buf[4..8] == b"ftyp" {
        parse_mp4_sidx_probe(buf)
    } else if buf.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        parse_webm_cues_probe(buf, file_size)
    } else if buf.len() < 8 {
        SidxProbeParse::NeedMoreBytes(65_536)
    } else {
        SidxProbeParse::Unsupported
    }
}

/// Parses ISO-BMFF top-level boxes (`ftyp`, `moov`, `sidx`) from the beginning of a fragmented MP4/M4A stream.
pub fn parse_mp4_sidx_probe(buf: &[u8]) -> SidxProbeParse {
    const MAX_HEADER_BYTES: u64 = 4 * 1024 * 1024;
    let mut pos: usize = 0;
    let mut init_bytes: Vec<u8> = Vec::new();

    while pos < buf.len() {
        if pos + 8 > buf.len() {
            let need = (pos as u64 + 65_536).min(MAX_HEADER_BYTES);
            return if need > buf.len() as u64 {
                SidxProbeParse::NeedMoreBytes(need)
            } else {
                SidxProbeParse::Unsupported
            };
        }

        let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        let box_type = &buf[pos + 4..pos + 8];
        let header_len: usize = if size32 == 1 { 16 } else { 8 };
        if pos + header_len > buf.len() {
            let need = (pos as u64 + 65_536).min(MAX_HEADER_BYTES);
            return if need > buf.len() as u64 {
                SidxProbeParse::NeedMoreBytes(need)
            } else {
                SidxProbeParse::Unsupported
            };
        }

        let box_size: u64 = if size32 == 1 {
            u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ])
        } else if size32 == 0 {
            return SidxProbeParse::Unsupported;
        } else {
            u64::from(size32)
        };

        if box_size < header_len as u64 {
            return SidxProbeParse::Unsupported;
        }
        let Some(box_end_u64) = (pos as u64).checked_add(box_size) else {
            return SidxProbeParse::Unsupported;
        };
        if box_end_u64 > MAX_HEADER_BYTES {
            return SidxProbeParse::Unsupported;
        }
        if box_end_u64 as usize > buf.len() {
            return SidxProbeParse::NeedMoreBytes(box_end_u64);
        }

        let box_end = box_end_u64 as usize;
        if box_type == b"moof" || box_type == b"mdat" {
            return SidxProbeParse::Unsupported;
        } else if box_type == b"ftyp" || box_type == b"moov" {
            init_bytes.extend_from_slice(&buf[pos..box_end]);
        } else if box_type == b"sidx" {
            if init_bytes.is_empty() {
                return SidxProbeParse::Unsupported;
            }
            let payload = &buf[pos + header_len..box_end];
            if payload.len() < 12 {
                return SidxProbeParse::Unsupported;
            }
            let version = payload[0];
            let timescale = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]);
            if timescale == 0 {
                return SidxProbeParse::Unsupported;
            }

            let (ept, first_offset, mut cursor) = match version {
                0 => {
                    if payload.len() < 20 {
                        return SidxProbeParse::Unsupported;
                    }
                    let e = u64::from(u32::from_be_bytes([
                        payload[12],
                        payload[13],
                        payload[14],
                        payload[15],
                    ]));
                    let f = u64::from(u32::from_be_bytes([
                        payload[16],
                        payload[17],
                        payload[18],
                        payload[19],
                    ]));
                    (e, f, 20_usize)
                }
                1 => {
                    if payload.len() < 28 {
                        return SidxProbeParse::Unsupported;
                    }
                    let e = u64::from_be_bytes([
                        payload[12],
                        payload[13],
                        payload[14],
                        payload[15],
                        payload[16],
                        payload[17],
                        payload[18],
                        payload[19],
                    ]);
                    let f = u64::from_be_bytes([
                        payload[20],
                        payload[21],
                        payload[22],
                        payload[23],
                        payload[24],
                        payload[25],
                        payload[26],
                        payload[27],
                    ]);
                    (e, f, 28_usize)
                }
                _ => return SidxProbeParse::Unsupported,
            };

            if cursor + 4 > payload.len() {
                return SidxProbeParse::Unsupported;
            }
            let ref_count = u16::from_be_bytes([payload[cursor + 2], payload[cursor + 3]]) as usize;
            cursor += 4;
            if ref_count == 0 || cursor + ref_count * 12 > payload.len() {
                return SidxProbeParse::Unsupported;
            }

            let mut segments = Vec::with_capacity(ref_count);
            let Some(mut cur_byte) = box_end_u64.checked_add(first_offset) else {
                return SidxProbeParse::Unsupported;
            };
            let mut cur_ticks = ept;
            let ts = f64::from(timescale);

            for _ in 0..ref_count {
                let word0 = u32::from_be_bytes([
                    payload[cursor],
                    payload[cursor + 1],
                    payload[cursor + 2],
                    payload[cursor + 3],
                ]);
                let ref_type = word0 >> 31;
                if ref_type != 0 {
                    return SidxProbeParse::Unsupported;
                }
                let ref_size = u64::from(word0 & 0x7FFF_FFFF);
                let sub_dur = u64::from(u32::from_be_bytes([
                    payload[cursor + 4],
                    payload[cursor + 5],
                    payload[cursor + 6],
                    payload[cursor + 7],
                ]));
                cursor += 12;

                let (Some(next_byte), Some(next_ticks)) =
                    (cur_byte.checked_add(ref_size), cur_ticks.checked_add(sub_dur))
                else {
                    return SidxProbeParse::Unsupported;
                };
                let start_sec = (cur_ticks as f64) / ts;
                let end_sec = (next_ticks as f64) / ts;
                segments.push(SidxSegment {
                    start_sec,
                    end_sec,
                    byte_start: cur_byte,
                    byte_len: ref_size,
                });
                cur_byte = next_byte;
                cur_ticks = next_ticks;
            }

            if segments.is_empty() {
                return SidxProbeParse::Unsupported;
            }
            return SidxProbeParse::Complete(Mp4SidxIndex {
                init_bytes,
                segments,
            });
        }

        pos = box_end;
    }

    if (buf.len() as u64) < MAX_HEADER_BYTES {
        SidxProbeParse::NeedMoreBytes((buf.len() as u64 + 65_536).min(MAX_HEADER_BYTES))
    } else {
        SidxProbeParse::Unsupported
    }
}

fn ebml_be(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |v, x| (v << 8) | u64::from(*x))
}

fn ebml_float(d: &[u8]) -> Option<f64> {
    match d.len() {
        4 => Some(f32::from_be_bytes(d.try_into().ok()?) as f64),
        8 => Some(f64::from_be_bytes(d.try_into().ok()?)),
        _ => None,
    }
}

/// EBML element header `(id, size_or_unknown, header_len)` at `pos`, or `Ok(None)` when truncated.
fn ebml_element(b: &[u8], pos: usize) -> Result<Option<(u64, Option<u64>, usize)>, ()> {
    let Some(&first) = b.get(pos) else {
        return Ok(None);
    };
    let id_len = first.leading_zeros() as usize + 1;
    if id_len > 4 {
        return Err(());
    }
    let Some(&s0) = b.get(pos + id_len) else {
        return Ok(None);
    };
    let size_len = s0.leading_zeros() as usize + 1;
    if size_len > 8 {
        return Err(());
    }
    let header = id_len + size_len;
    if pos + header > b.len() {
        return Ok(None);
    }
    let id = ebml_be(&b[pos..pos + id_len]);
    let raw = &b[pos + id_len..pos + header];
    let mask = if size_len == 8 { 0 } else { 0xFFu8 >> size_len };
    let value = raw[1..]
        .iter()
        .fold(u64::from(raw[0] & mask), |v, x| (v << 8) | u64::from(*x));
    let all_ones = (1u64 << (7 * size_len)) - 1;
    let size = (value != all_ones).then_some(value);
    Ok(Some((id, size, header)))
}

fn ebml_children(d: &[u8]) -> Result<Vec<(u64, &[u8])>, ()> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < d.len() {
        let Some((id, Some(size), header)) = ebml_element(d, pos)? else {
            return Err(());
        };
        let start = pos + header;
        let Some(end) = usize::try_from(size)
            .ok()
            .and_then(|s| start.checked_add(s))
            .filter(|e| *e <= d.len())
        else {
            return Err(());
        };
        out.push((id, &d[start..end]));
        pos = end;
    }
    Ok(out)
}

/// Parses EBML/Matroska `Info`, `Tracks`, and `Cues` from a progressive WebM/MKV stream.
pub fn parse_webm_cues_probe(b: &[u8], file_size: Option<u64>) -> SidxProbeParse {
    const MAX_HEADER_BYTES: u64 = 4 * 1024 * 1024;
    const EBML: u64 = 0x1A45_DFA3;
    const SEGMENT: u64 = 0x1853_8067;
    const INFO: u64 = 0x1549_A966;
    const TIMECODE_SCALE: u64 = 0x2A_D7B1;
    const DURATION: u64 = 0x4489;
    const TRACKS: u64 = 0x1654_AE6B;
    const CUES: u64 = 0x1C53_BB6B;
    const CUE_POINT: u64 = 0xBB;
    const CUE_TIME: u64 = 0xB3;
    const CUE_TRACK_POSITIONS: u64 = 0xB7;
    const CUE_CLUSTER_POSITION: u64 = 0xF1;
    const CLUSTER: u64 = 0x1F43_B675;

    let need = |target: u64| -> SidxProbeParse {
        let clamped = target.max(b.len() as u64 + 16).min(MAX_HEADER_BYTES);
        if clamped > b.len() as u64 {
            SidxProbeParse::NeedMoreBytes(clamped)
        } else {
            SidxProbeParse::Unsupported
        }
    };

    let Ok(el0) = ebml_element(b, 0) else {
        return SidxProbeParse::Unsupported;
    };
    let Some((id, Some(ebml_size), header)) = el0 else {
        return need(65_536);
    };
    if id != EBML {
        return SidxProbeParse::Unsupported;
    }
    let Some(ebml_end_u64) = (header as u64).checked_add(ebml_size) else {
        return SidxProbeParse::Unsupported;
    };
    if ebml_end_u64 > MAX_HEADER_BYTES {
        return SidxProbeParse::Unsupported;
    }
    let ebml_end = ebml_end_u64 as usize;
    if ebml_end > b.len() {
        return need(ebml_end_u64 + 16);
    }

    let Ok(seg_el) = ebml_element(b, ebml_end) else {
        return SidxProbeParse::Unsupported;
    };
    let Some((seg_id, seg_size, seg_header)) = seg_el else {
        return need(ebml_end_u64 + 65_536);
    };
    if seg_id != SEGMENT || seg_header < 4 {
        return SidxProbeParse::Unsupported;
    }
    let data = ebml_end + seg_header;
    let seg_end = seg_size.and_then(|s| (data as u64).checked_add(s));

    // Reconstruct header with unknown Segment size so concatenated Cue slices form a valid WebM.
    let mut init_bytes = b[..ebml_end].to_vec();
    init_bytes.extend_from_slice(&b[ebml_end..ebml_end + 4]);
    init_bytes.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);

    let mut scale = 1_000_000u64;
    let mut duration: Option<f64> = None;
    let (mut info_seen, mut tracks_seen) = (false, false);
    let mut cues_slice: Option<&[u8]> = None;
    let mut pos = data;

    loop {
        let Ok(el) = ebml_element(b, pos) else {
            return SidxProbeParse::Unsupported;
        };
        let Some((eid, esize_opt, eheader)) = el else {
            return need(pos as u64 + 65_536);
        };
        if eid == CLUSTER {
            break;
        }
        let Some(esize) = esize_opt else {
            return SidxProbeParse::Unsupported;
        };
        let Some(end_u64) = (pos as u64)
            .checked_add(eheader as u64)
            .and_then(|v| v.checked_add(esize))
        else {
            return SidxProbeParse::Unsupported;
        };
        if end_u64 > MAX_HEADER_BYTES {
            return SidxProbeParse::Unsupported;
        }
        let end = end_u64 as usize;
        if end > b.len() {
            if matches!(eid, INFO | TRACKS | CUES) || cues_slice.is_none() {
                return need(end_u64 + 16);
            }
            break;
        }
        let body = &b[pos + eheader..end];
        match eid {
            INFO => {
                init_bytes.extend_from_slice(&b[pos..end]);
                info_seen = true;
                let Ok(kids) = ebml_children(body) else {
                    return SidxProbeParse::Unsupported;
                };
                for (cid, v) in kids {
                    match cid {
                        TIMECODE_SCALE if !v.is_empty() => scale = ebml_be(v).max(1),
                        DURATION => duration = ebml_float(v),
                        _ => {}
                    }
                }
            }
            TRACKS => {
                init_bytes.extend_from_slice(&b[pos..end]);
                tracks_seen = true;
            }
            CUES => cues_slice = Some(body),
            _ => {}
        }
        if info_seen && tracks_seen && cues_slice.is_some() {
            break;
        }
        pos = end;
    }

    if !(info_seen && tracks_seen) {
        return SidxProbeParse::Unsupported;
    }
    let Some(cues_body) = cues_slice else {
        return SidxProbeParse::Unsupported;
    };
    let Ok(cue_children) = ebml_children(cues_body) else {
        return SidxProbeParse::Unsupported;
    };

    let mut points: Vec<(u64, u64)> = Vec::new();
    for (id, cp) in cue_children {
        if id != CUE_POINT {
            continue;
        }
        let Ok(cp_kids) = ebml_children(cp) else {
            return SidxProbeParse::Unsupported;
        };
        let mut time: Option<u64> = None;
        let mut cluster_pos: Option<u64> = None;
        for (cid, v) in cp_kids {
            match cid {
                CUE_TIME => time = Some(ebml_be(v)),
                CUE_TRACK_POSITIONS if cluster_pos.is_none() => {
                    let Ok(tp_kids) = ebml_children(v) else {
                        return SidxProbeParse::Unsupported;
                    };
                    cluster_pos = tp_kids
                        .into_iter()
                        .find(|(i, _)| *i == CUE_CLUSTER_POSITION)
                        .map(|(_, x)| ebml_be(x));
                }
                _ => {}
            }
        }
        if let (Some(t), Some(c)) = (time, cluster_pos) {
            let Some(abs_pos) = (data as u64).checked_add(c) else {
                return SidxProbeParse::Unsupported;
            };
            points.push((abs_pos, t));
        }
    }

    points.sort_unstable();
    points.dedup_by_key(|p| p.0);
    if points.is_empty() {
        return SidxProbeParse::Unsupported;
    }
    let Some(last_end) = seg_end.or(file_size) else {
        return SidxProbeParse::Unsupported;
    };

    let secs = |t: u64| t as f64 * (scale as f64) / 1e9;
    let total_dur = duration.map(|d| d * (scale as f64) / 1e9).unwrap_or(f64::INFINITY);
    let mut segments = Vec::with_capacity(points.len());
    for (i, &(c_pos, t)) in points.iter().enumerate() {
        let next = points.get(i + 1);
        let to = next.map(|n| n.0).unwrap_or(last_end);
        if to <= c_pos {
            continue;
        }
        segments.push(SidxSegment {
            start_sec: secs(t),
            end_sec: next.map(|n| secs(n.1)).unwrap_or(total_dur),
            byte_start: c_pos,
            byte_len: to - c_pos,
        });
    }
    if segments.is_empty() {
        return SidxProbeParse::Unsupported;
    }

    SidxProbeParse::Complete(Mp4SidxIndex {
        init_bytes,
        segments,
    })
}

/// Finds the minimal contiguous remote byte range covering `[start_sec..end_sec]` plus trim offset inside the first segment.
pub fn select_sidx_byte_range(
    index: &Mp4SidxIndex,
    start_sec: f64,
    end_sec: f64,
) -> Option<SelectedByteRange> {
    if index.segments.is_empty()
        || !start_sec.is_finite()
        || !end_sec.is_finite()
        || end_sec <= start_sec
    {
        return None;
    }
    let first = index
        .segments
        .iter()
        .rposition(|s| s.start_sec <= start_sec + 1e-6)
        .unwrap_or(0);
    let last = index
        .segments
        .iter()
        .position(|s| s.end_sec >= end_sec - 1e-6)
        .unwrap_or(index.segments.len() - 1)
        .max(first);

    let first_seg = index.segments[first];
    let last_seg = index.segments[last];
    let byte_start = first_seg.byte_start;
    let byte_end_inclusive = last_seg
        .byte_start
        .saturating_add(last_seg.byte_len.saturating_sub(1))
        .max(byte_start);
    let trim_offset_sec = (start_sec - first_seg.start_sec).max(0.0);

    Some(SelectedByteRange {
        byte_start,
        byte_end_inclusive,
        first_seg_start_sec: first_seg.start_sec,
        trim_offset_sec,
    })
}

/// Splits a remote inclusive byte range `[start..=end_inclusive]` into Prism-aligned bounded chunks
/// (`4 MiB` default, clamped to `chunk_cap` when the server specifies a smaller HTTP chunk size).
pub fn plan_byte_chunks_for_range_with_cap(
    start: u64,
    end_inclusive: u64,
    chunk_cap: Option<u64>,
) -> Vec<(u64, u64)> {
    if end_inclusive < start {
        return Vec::new();
    }
    let base_chunk: u64 = 4 * 1024 * 1024;
    let chunk_size = match chunk_cap.filter(|&c| c > 0) {
        Some(cap) => cap.clamp(512 * 1024, base_chunk),
        None => base_chunk,
    };
    let mut chunks = Vec::new();
    let mut offset = start;
    while offset <= end_inclusive {
        let end = offset.saturating_add(chunk_size - 1).min(end_inclusive);
        chunks.push((offset, end));
        if end == u64::MAX {
            break;
        }
        offset = end + 1;
    }
    chunks
}

/// Splits a remote inclusive byte range `[start..=end_inclusive]` into 2 MiB (or 4 MiB above 200 MiB) chunks.
#[cfg(test)]
pub fn plan_byte_chunks_for_range(start: u64, end_inclusive: u64) -> Vec<(u64, u64)> {
    if end_inclusive < start {
        return Vec::new();
    }
    let span = end_inclusive - start + 1;
    let chunk_size: u64 = if span > 200 * 1024 * 1024 {
        4 * 1024 * 1024
    } else {
        2 * 1024 * 1024
    };
    let mut chunks = Vec::new();
    let mut offset = start;
    while offset <= end_inclusive {
        let end = offset.saturating_add(chunk_size - 1).min(end_inclusive);
        chunks.push((offset, end));
        if end == u64::MAX {
            break;
        }
        offset = end + 1;
    }
    chunks
}

/// Splits `total_size` into inclusive `(start, end)` byte ranges sized to stay well below
/// single-request server throttling thresholds (`2 MiB` normal, `4 MiB` above `200 MiB`).
#[cfg(test)]
pub fn plan_byte_chunks(total_size: u64) -> Vec<(u64, u64)> {
    if total_size == 0 {
        return Vec::new();
    }
    plan_byte_chunks_for_range(0, total_size - 1)
}

/// Formats HTTP headers as CRLF-delimited lines suitable for FFmpeg's `-headers` option.
pub fn format_ffmpeg_headers(headers: &[(String, String)]) -> Option<String> {
    if headers.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (k, v) in headers {
        let kt = k.trim();
        let vt = v.trim();
        if !kt.is_empty() && !vt.is_empty() && !kt.eq_ignore_ascii_case("range") {
            out.push_str(kt);
            out.push_str(": ");
            out.push_str(vt);
            out.push_str("\r\n");
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn build_header_map(headers: &[(String, String)]) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (k, v) in headers {
        let kt = k.trim();
        if kt.is_empty()
            || kt.eq_ignore_ascii_case("range")
            || kt.eq_ignore_ascii_case("host")
            || kt.eq_ignore_ascii_case("content-length")
        {
            continue;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(kt.as_bytes()),
            HeaderValue::from_str(v.trim()),
        ) {
            map.insert(name, val);
        }
    }
    map
}

/// Probes whether `spec.url` supports HTTP byte-range requests (`206 Partial Content`) and returns exact total bytes.
async fn probe_range_size(client: &reqwest::Client, spec: &DirectStreamSpec) -> Result<u64, FastDlError> {
    if !matches!(spec.protocol.as_str(), "https" | "http") {
        return Err(FastDlError::Fallback(format!(
            "Protokol {} tidak mendukung HTTP Range paralel",
            spec.protocol
        )));
    }
    let mut req = client.get(&spec.url).header(RANGE, "bytes=0-0");
    let custom_headers = build_header_map(&spec.headers);
    if !custom_headers.is_empty() {
        req = req.headers(custom_headers);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| FastDlError::Fallback(format!("Probe range gagal: {e}")))?;

    if resp.status() != StatusCode::PARTIAL_CONTENT {
        return Err(FastDlError::Fallback(format!(
            "Server mengembalikan HTTP {} (bukan 206 Partial Content)",
            resp.status()
        )));
    }

    let total = resp
        .headers()
        .get(CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_content_range_total)
        .or(spec.filesize)
        .ok_or_else(|| {
            FastDlError::Fallback("Ukuran total file tidak tersedia di Content-Range".to_string())
        })?;

    Ok(total)
}

async fn download_chunk_with_retries(
    client: &reqwest::Client,
    spec: &DirectStreamSpec,
    start: u64,
    end: u64,
    shared_downloaded: &Arc<AtomicU64>,
    cancel_rx: &watch::Receiver<bool>,
) -> Result<Vec<u8>, FastDlError> {
    let expected_len = (end - start + 1) as usize;
    let range_val = format!("bytes={start}-{end}");
    let base_headers = build_header_map(&spec.headers);

    for attempt in 0..3_usize {
        if *cancel_rx.borrow() {
            return Err(FastDlError::Cancelled);
        }

        let mut req = client.get(&spec.url).header(RANGE, &range_val);
        if !base_headers.is_empty() {
            req = req.headers(base_headers.clone());
        }

        let send_res = req.send().await;
        match send_res {
            Ok(resp) if resp.status() == StatusCode::PARTIAL_CONTENT || resp.status().is_success() => {
                let mut chunk_buf = Vec::with_capacity(expected_len);
                let mut stream = resp.bytes_stream();
                let mut failed = false;

                while let Some(item) = stream.next().await {
                    if *cancel_rx.borrow() {
                        return Err(FastDlError::Cancelled);
                    }
                    match item {
                        Ok(bytes) => {
                            shared_downloaded.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                            chunk_buf.extend_from_slice(&bytes);
                        }
                        Err(_) => {
                            // Roll back partial progress from failed chunk attempt before retry
                            shared_downloaded
                                .fetch_sub((chunk_buf.len() as u64).min(shared_downloaded.load(Ordering::Relaxed)), Ordering::Relaxed);
                            failed = true;
                            break;
                        }
                    }
                }

                if !failed && chunk_buf.len() >= expected_len {
                    chunk_buf.truncate(expected_len);
                    return Ok(chunk_buf);
                }
            }
            Ok(resp) if resp.status() == StatusCode::FORBIDDEN || resp.status() == StatusCode::UNAUTHORIZED => {
                return Err(FastDlError::Fallback(format!(
                    "Server menolak koneksi Range (HTTP {})",
                    resp.status()
                )));
            }
            _ => {}
        }

        if attempt < 2 {
            let backoff_ms = 300 * (attempt as u64 + 1) * 2;
            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
        }
    }

    Err(FastDlError::Fallback(format!(
        "Gagal mengunduh segmen {start}-{end} setelah 3 percobaan"
    )))
}

async fn fetch_range_bytes(
    client: &reqwest::Client,
    spec: &DirectStreamSpec,
    start: u64,
    end_inclusive: u64,
) -> Result<(Vec<u8>, Option<u64>), FastDlError> {
    let range_val = format!("bytes={start}-{end_inclusive}");
    let base_headers = build_header_map(&spec.headers);

    for attempt in 0..2_usize {
        let mut req = client.get(&spec.url).header(RANGE, &range_val);
        if !base_headers.is_empty() {
            req = req.headers(base_headers.clone());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| FastDlError::Fallback(format!("Gagal membaca header indeks media: {e}")))?;

        let status = resp.status();
        if status == StatusCode::PARTIAL_CONTENT || status.is_success() {
            let total_size = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total)
                .or(spec.filesize);
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| FastDlError::Fallback(format!("Gagal membaca byte indeks media: {e}")))?;
            return Ok((bytes.to_vec(), total_size));
        }

        if attempt == 0
            && (status == StatusCode::FORBIDDEN || status == StatusCode::SERVICE_UNAVAILABLE)
        {
            tokio::time::sleep(Duration::from_secs(3)).await;
            continue;
        }
        return Err(FastDlError::Fallback(format!(
            "Header indeks media mengembalikan HTTP {status}"
        )));
    }

    Err(FastDlError::Fallback("Gagal membaca header indeks media".to_string()))
}

async fn fetch_media_index(
    client: &reqwest::Client,
    spec: &DirectStreamSpec,
) -> Result<Mp4SidxIndex, FastDlError> {
    if !matches!(spec.protocol.as_str(), "https" | "http") {
        return Err(FastDlError::Fallback("Protokol bukan HTTP(S)".to_string()));
    }
    let (mut buf, mut known_size) = fetch_range_bytes(client, spec, 0, 65_535).await?;
    known_size = known_size.or(spec.filesize);

    for _ in 0..6 {
        match parse_media_index_probe(&buf, known_size) {
            SidxProbeParse::Complete(idx) => return Ok(idx),
            SidxProbeParse::Unsupported => {
                return Err(FastDlError::Fallback(
                    "Stream tidak memiliki indeks segmen MP4 sidx atau WebM Cues di awal file".to_string(),
                ));
            }
            SidxProbeParse::NeedMoreBytes(target_end) => {
                let start = buf.len() as u64;
                let bounded_end = target_end.min(4 * 1024 * 1024);
                if bounded_end <= start {
                    return Err(FastDlError::Fallback("Ukuran header indeks media tidak valid".to_string()));
                }
                let (more, sz) = fetch_range_bytes(client, spec, start, bounded_end - 1).await?;
                if known_size.is_none() {
                    known_size = sz;
                }
                if more.is_empty() {
                    return Err(FastDlError::Fallback("Header indeks media terpotong".to_string()));
                }
                buf.extend_from_slice(&more);
            }
        }
    }
    Err(FastDlError::Fallback("Header indeks media terlalu besar (>4 MiB)".to_string()))
}

/// Fetches and caches segment indexes (`sidx` or WebM `Cues`) for video (+ optional separate audio) once per job.
pub async fn fetch_cached_sidx_pair(
    streams: &ResolvedDirectStreams,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<CachedSidxPair, FastDlError> {
    let client = fast_download_http_client().map_err(FastDlError::Fallback)?;
    let fetch_fut = async {
        if let Some(ref audio_spec) = streams.audio {
            let (v, a) = tokio::try_join!(
                fetch_media_index(client, &streams.video),
                fetch_media_index(client, audio_spec),
            )?;
            Ok(CachedSidxPair {
                video: v,
                audio: Some(a),
            })
        } else {
            let v = fetch_media_index(client, &streams.video).await?;
            Ok(CachedSidxPair {
                video: v,
                audio: None,
            })
        }
    };

    tokio::select! {
        _ = &mut *cancel_rx => Err(FastDlError::Cancelled),
        res = fetch_fut => res,
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_segmented_range(
    client: &'static reqwest::Client,
    spec: DirectStreamSpec,
    dest_path: PathBuf,
    init_prefix: &[u8],
    remote_start: u64,
    remote_end_inclusive: u64,
    max_workers: usize,
    shared_downloaded: Arc<AtomicU64>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<(), FastDlError> {
    if remote_end_inclusive < remote_start {
        return Err(FastDlError::Fallback("Rentang byte segmen kosong".to_string()));
    }
    let range_span = remote_end_inclusive - remote_start + 1;
    let init_offset = init_prefix.len() as u64;
    let total_file_size = init_offset + range_span;

    let prealloc_path = dest_path.clone();
    let init_vec = init_prefix.to_vec();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let mut f = std::fs::File::create(&prealloc_path)
            .map_err(|e| format!("Gagal membuat file sementara {}: {e}", prealloc_path.display()))?;
        f.set_len(total_file_size)
            .map_err(|e| format!("Gagal mengalokasi ruang disk: {e}"))?;
        if !init_vec.is_empty() {
            f.write_all(&init_vec)
                .map_err(|e| format!("Gagal menulis header media: {e}"))?;
        }
        Ok(())
    })
    .await
    .map_err(|e| FastDlError::Fallback(format!("Task alokasi gagal: {e}")))?
    .map_err(FastDlError::Fallback)?;

    let chunks = Arc::new(plan_byte_chunks_for_range_with_cap(
        remote_start,
        remote_end_inclusive,
        spec.http_chunk_size,
    ));
    let next_idx = Arc::new(AtomicUsize::new(0));
    let workers = choose_worker_count(range_span, max_workers).min(chunks.len().max(1));

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let spec_c = spec.clone();
        let path_c = dest_path.clone();
        let chunks_c = Arc::clone(&chunks);
        let next_c = Arc::clone(&next_idx);
        let dl_c = Arc::clone(&shared_downloaded);
        let cancel_c = cancel_rx.clone();

        handles.push(tokio::spawn(async move {
            let mut file = tokio::task::spawn_blocking(move || {
                std::fs::OpenOptions::new().write(true).open(&path_c)
            })
            .await
            .map_err(|e| FastDlError::Fallback(format!("Gagal membuka handle tulis: {e}")))?
            .map_err(|e| FastDlError::Fallback(format!("Gagal membuka file tulis: {e}")))?;

            loop {
                if *cancel_c.borrow() {
                    return Err(FastDlError::Cancelled);
                }
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= chunks_c.len() {
                    break;
                }
                let (r_start, r_end) = chunks_c[idx];
                let data =
                    download_chunk_with_retries(client, &spec_c, r_start, r_end, &dl_c, &cancel_c)
                        .await?;
                let file_offset = init_offset + (r_start - remote_start);

                let (returned_file, write_res) = tokio::task::spawn_blocking(move || {
                    let res = file
                        .seek(SeekFrom::Start(file_offset))
                        .and_then(|_| file.write_all(&data));
                    (file, res)
                })
                .await
                .map_err(|e| FastDlError::Fallback(format!("Task tulis segmen gagal: {e}")))?;

                file = returned_file;
                write_res.map_err(|e| FastDlError::Fallback(format!("Gagal menulis segmen: {e}")))?;
            }

            let _ = tokio::task::spawn_blocking(move || file.flush()).await;
            Ok::<(), FastDlError>(())
        }));
    }

    let mut first_err: Option<FastDlError> = None;
    for h in handles {
        match h.await {
            Ok(Ok(())) => {}
            Ok(Err(FastDlError::Cancelled)) => return Err(FastDlError::Cancelled),
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(FastDlError::Fallback(format!("Worker segmen panik: {e}")));
                }
            }
        }
    }

    if let Some(err) = first_err {
        return Err(err);
    }

    Ok(())
}

fn spawn_progress_reporter(
    shared_downloaded: Arc<AtomicU64>,
    total_bytes: u64,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    mut cancel_watch: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    let tx = event_tx.clone();
    let label_own = label.to_string();
    tokio::spawn(async move {
        let start = Instant::now();
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        loop {
            tokio::select! {
                _ = interval.tick() => {
                    let done = shared_downloaded.load(Ordering::Relaxed);
                    let pct = if total_bytes > 0 {
                        ((done as f64 / total_bytes as f64) * 100.0).clamp(0.0, 99.9) as f32
                    } else {
                        0.0
                    };
                    let elapsed = start.elapsed().as_secs_f64().max(0.1);
                    let bps = done as f64 / elapsed;
                    let mib_s = bps / (1024.0 * 1024.0);
                    let eta_secs = if bps > 1024.0 && total_bytes > done {
                        Some((total_bytes - done) as f64 / bps)
                    } else {
                        None
                    };
                    let _ = tx.send(DownloadEvent::Progress {
                        index: idx,
                        total,
                        label: label_own.clone(),
                        percent: Some(pct),
                        speed: Some(format!("{mib_s:.2}MiB/s")),
                        eta: eta_secs.map(format_timestamp),
                        eta_secs,
                    });
                }
                res = cancel_watch.changed() => {
                    if res.is_err() || *cancel_watch.borrow() {
                        break;
                    }
                }
            }
        }
    })
}

/// Downloads ONLY the exact ISO-BMFF `sidx` segment ranges covering `[start_sec..end_sec]`
/// via parallel 2 MiB HTTP Range connections (eliminating YouTube's single-stream 0.70x throttle).
#[allow(clippy::too_many_arguments)]
pub async fn download_clip_segments_fast(
    streams: &ResolvedDirectStreams,
    sidx_pair: &CachedSidxPair,
    start_sec: f64,
    end_sec: f64,
    work_dir: &Path,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<DownloadedClipSegments, FastDlError> {
    let client = fast_download_http_client().map_err(FastDlError::Fallback)?;

    let v_range = select_sidx_byte_range(&sidx_pair.video, start_sec, end_sec).ok_or_else(|| {
        FastDlError::Fallback("Timestamp klip di luar rentang indeks sidx video".to_string())
    })?;
    let a_range = match (&streams.audio, &sidx_pair.audio) {
        (Some(_), Some(a_idx)) => Some(
            select_sidx_byte_range(a_idx, start_sec, end_sec).ok_or_else(|| {
                FastDlError::Fallback(
                    "Timestamp klip di luar rentang indeks sidx audio".to_string(),
                )
            })?,
        ),
        (Some(_), None) => {
            return Err(FastDlError::Fallback(
                "Stream audio tidak memiliki indeks sidx".to_string(),
            ));
        }
        _ => None,
    };

    let v_span = v_range.byte_end_inclusive - v_range.byte_start + 1;
    let a_span = a_range
        .as_ref()
        .map_or(0, |r| r.byte_end_inclusive - r.byte_start + 1);
    let total_bytes = v_span + a_span;
    let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);
    let v_max = max_workers_for_stream(&streams.video.url, false);
    let a_max = streams
        .audio
        .as_ref()
        .map_or(0, |a| max_workers_for_stream(&a.url, true));
    let workers =
        choose_worker_count(v_span, v_max) + a_range.as_ref().map_or(0, |_| choose_worker_count(a_span, a_max));

    let _ = event_tx.send(DownloadEvent::Log(format!(
        "Prism Fast Clip: mengunduh {total_mb:.1} MiB segmen klip dengan {workers} koneksi HTTP/1.1 paralel (bebas throttle YouTube)..."
    )));

    let sanitize_ext = |ext: &str, default_ext: &str| -> String {
        match ext.trim().to_ascii_lowercase().as_str() {
            "mp4" | "webm" | "m4a" | "mkv" => ext.trim().to_ascii_lowercase(),
            _ => default_ext.to_string(),
        }
    };
    let v_ext = sanitize_ext(&streams.video.ext, "mp4");
    let a_ext = streams
        .audio
        .as_ref()
        .map_or_else(|| "m4a".to_string(), |a| sanitize_ext(&a.ext, "m4a"));

    let video_path = work_dir.join(format!("_fast_clip_v_{idx}.{v_ext}"));
    let audio_path = work_dir.join(format!("_fast_clip_a_{idx}.{a_ext}"));
    let _ = std::fs::remove_file(&video_path);
    let _ = std::fs::remove_file(&audio_path);

    let (cancel_tx, cancel_watch) = watch::channel(false);
    let shared_downloaded = Arc::new(AtomicU64::new(0));
    let prog_handle = spawn_progress_reporter(
        Arc::clone(&shared_downloaded),
        total_bytes,
        idx,
        total,
        &format!("{label} (unduh cepat)"),
        event_tx,
        cancel_watch.clone(),
    );

    let dl_fut = async {
        if let (Some(audio_spec), Some(ar)) = (&streams.audio, a_range.as_ref()) {
            let a_init = sidx_pair
                .audio
                .as_ref()
                .map(|a| a.init_bytes.as_slice())
                .unwrap_or(&[]);
            tokio::try_join!(
                download_segmented_range(
                    client,
                    streams.video.clone(),
                    video_path.clone(),
                    &sidx_pair.video.init_bytes,
                    v_range.byte_start,
                    v_range.byte_end_inclusive,
                    v_max,
                    Arc::clone(&shared_downloaded),
                    cancel_watch.clone(),
                ),
                download_segmented_range(
                    client,
                    audio_spec.clone(),
                    audio_path.clone(),
                    a_init,
                    ar.byte_start,
                    ar.byte_end_inclusive,
                    a_max,
                    Arc::clone(&shared_downloaded),
                    cancel_watch.clone(),
                ),
            )?;
            Ok::<(), FastDlError>(())
        } else {
            download_segmented_range(
                client,
                streams.video.clone(),
                video_path.clone(),
                &sidx_pair.video.init_bytes,
                v_range.byte_start,
                v_range.byte_end_inclusive,
                v_max,
                Arc::clone(&shared_downloaded),
                cancel_watch.clone(),
            )
            .await
        }
    };

    let dl_res = tokio::select! {
        _ = &mut *cancel_rx => {
            let _ = cancel_tx.send(true);
            Err(FastDlError::Cancelled)
        }
        res = dl_fut => {
            let _ = cancel_tx.send(true);
            res
        }
    };
    let _ = prog_handle.await;

    if let Err(e) = dl_res {
        let _ = std::fs::remove_file(&video_path);
        let _ = std::fs::remove_file(&audio_path);
        return Err(e);
    }

    Ok(DownloadedClipSegments {
        video_path,
        audio_path: a_range.map(|_| audio_path),
        video_trim_offset_sec: v_range.trim_offset_sec,
        audio_trim_offset_sec: a_range.map(|r| r.trim_offset_sec),
    })
}

/// Downloads a full video using parallel HTTP byte-range segments (Prism-style) concurrently for
/// video (up to 12 connections) and audio (up to 4 connections), then muxes cleanly with `-c copy`.
#[allow(clippy::too_many_arguments)]
pub async fn download_full_video_fast(
    streams: &ResolvedDirectStreams,
    ffmpeg_path: &Path,
    output_path: &Path,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<PathBuf, FastDlError> {
    let client = fast_download_http_client().map_err(FastDlError::Fallback)?;

    let (video_size, audio_size) = if let Some(ref audio_spec) = streams.audio {
        let (v, a) = tokio::try_join!(
            probe_range_size(client, &streams.video),
            probe_range_size(client, audio_spec),
        )?;
        (v, Some(a))
    } else {
        (probe_range_size(client, &streams.video).await?, None)
    };

    let total_bytes = video_size + audio_size.unwrap_or(0);
    let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);
    let v_max = max_workers_for_stream(&streams.video.url, false);
    let a_max = streams
        .audio
        .as_ref()
        .map_or(0, |a| max_workers_for_stream(&a.url, true));
    let _ = event_tx.send(DownloadEvent::Log(format!(
        "Prism Fast Engine: mengunduh {total_mb:.1} MiB dengan {} koneksi HTTP/1.1 paralel...",
        choose_worker_count(video_size, v_max) + audio_size.map_or(0, |a| choose_worker_count(a, a_max))
    )));

    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("clipper_fast");
    let v_tmp = parent.join(format!("{stem}._fast_v.tmp"));
    let a_tmp = parent.join(format!("{stem}._fast_a.tmp"));
    let mux_tmp = parent.join(format!("{stem}._fast_mux.mp4"));
    let _ = std::fs::remove_file(&v_tmp);
    let _ = std::fs::remove_file(&a_tmp);
    let _ = std::fs::remove_file(&mux_tmp);

    let (cancel_tx, cancel_watch) = watch::channel(false);
    let shared_downloaded = Arc::new(AtomicU64::new(0));
    let prog_handle = spawn_progress_reporter(
        Arc::clone(&shared_downloaded),
        total_bytes,
        idx,
        total,
        label,
        event_tx,
        cancel_watch.clone(),
    );

    let dl_fut = async {
        if let (Some(audio_spec), Some(a_len)) = (&streams.audio, audio_size) {
            tokio::try_join!(
                download_segmented_range(
                    client,
                    streams.video.clone(),
                    v_tmp.clone(),
                    &[],
                    0,
                    video_size - 1,
                    v_max,
                    Arc::clone(&shared_downloaded),
                    cancel_watch.clone(),
                ),
                download_segmented_range(
                    client,
                    audio_spec.clone(),
                    a_tmp.clone(),
                    &[],
                    0,
                    a_len - 1,
                    a_max,
                    Arc::clone(&shared_downloaded),
                    cancel_watch.clone(),
                ),
            )?;
            Ok::<(), FastDlError>(())
        } else {
            download_segmented_range(
                client,
                streams.video.clone(),
                v_tmp.clone(),
                &[],
                0,
                video_size - 1,
                v_max,
                Arc::clone(&shared_downloaded),
                cancel_watch.clone(),
            )
            .await
        }
    };

    let dl_res = tokio::select! {
        _ = &mut *cancel_rx => {
            let _ = cancel_tx.send(true);
            Err(FastDlError::Cancelled)
        }
        res = dl_fut => {
            let _ = cancel_tx.send(true);
            res
        }
    };

    let _ = prog_handle.await;

    if let Err(err) = dl_res {
        let _ = std::fs::remove_file(&v_tmp);
        let _ = std::fs::remove_file(&a_tmp);
        return Err(err);
    }

    let _ = event_tx.send(DownloadEvent::Progress {
        index: idx,
        total,
        label: format!("{label} (muxing)"),
        percent: Some(99.9),
        speed: None,
        eta: Some("00:01".to_string()),
        eta_secs: Some(1.0),
    });

    if let Some(ref audio_spec) = streams.audio {
        let copy_audio = audio_spec.ext.eq_ignore_ascii_case("m4a")
            || audio_spec.acodec.contains("mp4a");
        let mut cmd = Command::new(ffmpeg_path);
        cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(&v_tmp)
            .arg("-i")
            .arg(&a_tmp);
        if copy_audio {
            cmd.args(["-c", "copy"]);
        } else {
            cmd.args(["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]);
        }
        cmd.args(["-movflags", "+faststart"])
            .arg(&mux_tmp)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mux_out = cmd.output().await;
        let _ = std::fs::remove_file(&v_tmp);
        let _ = std::fs::remove_file(&a_tmp);

        match mux_out {
            Ok(out) if out.status.success() && mux_tmp.is_file() => {
                if output_path.exists() {
                    let _ = std::fs::remove_file(output_path);
                }
                std::fs::rename(&mux_tmp, output_path).map_err(|e| {
                    let _ = std::fs::remove_file(&mux_tmp);
                    FastDlError::Fallback(format!("Gagal menyimpan hasil mux: {e}"))
                })?;
            }
            Ok(out) => {
                let _ = std::fs::remove_file(&mux_tmp);
                let err_txt = String::from_utf8_lossy(&out.stderr);
                return Err(FastDlError::Fallback(format!(
                    "FFmpeg mux gagal: {}",
                    err_txt.trim()
                )));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&mux_tmp);
                return Err(FastDlError::Fallback(format!("Gagal menjalankan FFmpeg mux: {e}")));
            }
        }
    } else {
        if output_path.exists() {
            let _ = std::fs::remove_file(output_path);
        }
        std::fs::rename(&v_tmp, output_path).map_err(|e| {
            let _ = std::fs::remove_file(&v_tmp);
            FastDlError::Fallback(format!("Gagal memindahkan file unduhan: {e}"))
        })?;
    }

    let _ = event_tx.send(DownloadEvent::Progress {
        index: idx,
        total,
        label: label.to_string(),
        percent: Some(100.0),
        speed: None,
        eta: Some("00:00".to_string()),
        eta_secs: Some(0.0),
    });

    Ok(output_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_content_range_total() {
        assert_eq!(parse_content_range_total("bytes 0-0/123456"), Some(123456));
        assert_eq!(parse_content_range_total("bytes 0-1023/987654321"), Some(987654321));
        assert_eq!(parse_content_range_total("bytes 0-0/*"), None);
        assert_eq!(parse_content_range_total("bytes 0-0/0"), None);
        assert_eq!(parse_content_range_total("invalid"), None);
    }

    #[test]
    fn test_plan_byte_chunks_and_workers() {
        assert!(plan_byte_chunks(0).is_empty());

        let small = plan_byte_chunks(3 * 1024 * 1024);
        assert_eq!(small, vec![(0, 2 * 1024 * 1024 - 1), (2 * 1024 * 1024, 3 * 1024 * 1024 - 1)]);
        assert_eq!(choose_worker_count(3 * 1024 * 1024, 12), 2);
        assert_eq!(choose_worker_count(10 * 1024 * 1024, 12), 6);
        assert_eq!(choose_worker_count(80 * 1024 * 1024, 12), 12);
        assert_eq!(choose_worker_count(80 * 1024 * 1024, 4), 4);

        let large = plan_byte_chunks(210 * 1024 * 1024);
        assert_eq!(large[0], (0, 4 * 1024 * 1024 - 1));
        assert_eq!(large.last().unwrap().1, 210 * 1024 * 1024 - 1);
    }

    #[test]
    fn test_plan_byte_chunks_for_range() {
        let chunks = plan_byte_chunks_for_range(1000, 1000 + 3 * 1024 * 1024 - 1);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], (1000, 1000 + 2 * 1024 * 1024 - 1));
        assert_eq!(chunks[1], (1000 + 2 * 1024 * 1024, 1000 + 3 * 1024 * 1024 - 1));
    }

    fn build_test_mp4_with_sidx(version: u8, entries: &[(u32, u32)], timescale: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let make_box = |fourcc: &[u8; 4], payload: &[u8]| -> Vec<u8> {
            let sz = (8 + payload.len()) as u32;
            let mut b = Vec::with_capacity(sz as usize);
            b.extend_from_slice(&sz.to_be_bytes());
            b.extend_from_slice(fourcc);
            b.extend_from_slice(payload);
            b
        };
        out.extend_from_slice(&make_box(b"ftyp", b"dash\0\0\0\0iso6"));
        out.extend_from_slice(&make_box(b"moov", b"\x00\x00\x00\x08mvhd"));

        let mut sp = Vec::new();
        sp.push(version);
        sp.extend_from_slice(&[0, 0, 0]); // flags
        sp.extend_from_slice(&1_u32.to_be_bytes()); // reference_ID
        sp.extend_from_slice(&timescale.to_be_bytes());
        if version == 0 {
            sp.extend_from_slice(&0_u32.to_be_bytes()); // earliest_presentation_time
            sp.extend_from_slice(&0_u32.to_be_bytes()); // first_offset
        } else {
            sp.extend_from_slice(&10_000_u64.to_be_bytes()); // earliest_presentation_time (10s @ 1000Hz)
            sp.extend_from_slice(&128_u64.to_be_bytes()); // first_offset
        }
        sp.extend_from_slice(&0_u16.to_be_bytes()); // reserved
        sp.extend_from_slice(&(entries.len() as u16).to_be_bytes());
        for &(sz, dur) in entries {
            sp.extend_from_slice(&(sz & 0x7FFF_FFFF).to_be_bytes());
            sp.extend_from_slice(&dur.to_be_bytes());
            sp.extend_from_slice(&0x9000_0000_u32.to_be_bytes());
        }
        out.extend_from_slice(&make_box(b"sidx", &sp));
        out
    }

    #[test]
    fn test_parse_mp4_sidx_and_select_range() {
        let v0 = build_test_mp4_with_sidx(0, &[(1000, 5000), (2000, 5000), (3000, 5000)], 1000);
        // Truncated probe must ask for full sidx box
        let partial = &v0[..v0.len() - 4];
        match parse_mp4_sidx_probe(partial) {
            SidxProbeParse::NeedMoreBytes(n) => assert_eq!(n, v0.len() as u64),
            other => panic!("Expected NeedMoreBytes, got {:?}", std::mem::discriminant(&other)),
        }

        let idx0 = match parse_mp4_sidx_probe(&v0) {
            SidxProbeParse::Complete(i) => i,
            _ => panic!("Expected Complete sidx v0"),
        };
        assert_eq!(idx0.segments.len(), 3);
        assert_eq!(idx0.init_bytes.len(), (8 + 12) + (8 + 8));
        assert_eq!(idx0.segments[0].byte_start, v0.len() as u64);
        assert_eq!(idx0.segments[1].byte_start, v0.len() as u64 + 1000);
        assert_eq!(idx0.segments[2].byte_start, v0.len() as u64 + 3000);

        let sel = select_sidx_byte_range(&idx0, 6.5, 12.0).expect("should select segs 1..=2");
        assert_eq!(sel.byte_start, v0.len() as u64 + 1000);
        assert_eq!(sel.byte_end_inclusive, v0.len() as u64 + 1000 + 2000 + 3000 - 1);
        assert!((sel.first_seg_start_sec - 5.0).abs() < 0.001);
        assert!((sel.trim_offset_sec - 1.5).abs() < 0.001);

        // Also test version=1 with non-zero ept & first_offset
        let v1 = build_test_mp4_with_sidx(1, &[(500, 4000), (600, 4000)], 1000);
        let idx1 = match parse_mp4_sidx_probe(&v1) {
            SidxProbeParse::Complete(i) => i,
            _ => panic!("Expected Complete sidx v1"),
        };
        assert_eq!(idx1.segments[0].byte_start, v1.len() as u64 + 128);
        assert!((idx1.segments[0].start_sec - 10.0).abs() < 0.001);
        assert!((idx1.segments[1].end_sec - 18.0).abs() < 0.001);
    }

    #[test]
    fn test_format_ffmpeg_headers() {
        let headers = vec![
            ("User-Agent".to_string(), "Mozilla/5.0".to_string()),
            ("Range".to_string(), "bytes=0-100".to_string()),
            ("Referer".to_string(), "https://www.youtube.com/".to_string()),
        ];
        let formatted = format_ffmpeg_headers(&headers).unwrap();
        assert_eq!(
            formatted,
            "User-Agent: Mozilla/5.0\r\nReferer: https://www.youtube.com/\r\n"
        );
        assert!(!formatted.contains("Range:"));
        assert!(format_ffmpeg_headers(&[]).is_none());
    }

    #[test]
    fn test_cookie_header_from_ytdlp() {
        let raw = "SID=abc123; Domain=.youtube.com; Path=/; Secure; HttpOnly; HSID=xyz789; SameSite=None";
        assert_eq!(
            cookie_header_from_ytdlp(raw).as_deref(),
            Some("SID=abc123; HSID=xyz789")
        );
        assert_eq!(cookie_header_from_ytdlp("Domain=.youtube.com; Secure"), None);
    }

    #[test]
    fn test_googlevideo_worker_cap_and_chunk_cap() {
        assert_eq!(
            max_workers_for_stream("https://rr3---sn-qxaelnlz.googlevideo.com/videoplayback?id=1", false),
            4
        );
        assert_eq!(
            max_workers_for_stream("https://rr3---sn-qxaelnlz.googlevideo.com/videoplayback?id=1", true),
            2
        );
        assert_eq!(max_workers_for_stream("https://cdn.example.com/v.mp4", false), 10);

        let chunks_4m = plan_byte_chunks_for_range_with_cap(0, 10 * 1024 * 1024 - 1, None);
        assert_eq!(chunks_4m.len(), 3);
        assert_eq!(chunks_4m[0], (0, 4 * 1024 * 1024 - 1));

        let chunks_capped =
            plan_byte_chunks_for_range_with_cap(0, 5 * 1024 * 1024 - 1, Some(2 * 1024 * 1024));
        assert_eq!(chunks_capped.len(), 3);
        assert_eq!(chunks_capped[0], (0, 2 * 1024 * 1024 - 1));
    }

    fn ebml_el(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut v = id.to_vec();
        let mut size = (body.len() as u64).to_be_bytes();
        size[0] = 0x01;
        v.extend_from_slice(&size);
        v.extend_from_slice(body);
        v
    }

    fn ebml_uint(id: &[u8], n: u64) -> Vec<u8> {
        ebml_el(id, &n.to_be_bytes())
    }

    fn ebml_cue(time: u64, cluster_offset: u64) -> Vec<u8> {
        let pos = [ebml_uint(&[0xF7], 1), ebml_uint(&[0xF1], cluster_offset)].concat();
        ebml_el(&[0xBB], &[ebml_uint(&[0xB3], time), ebml_el(&[0xB7], &pos)].concat())
    }

    #[test]
    fn test_parse_webm_cues_and_select_range() {
        let ebml = ebml_el(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_uint(&[0x42, 0x82], 1));
        let info = ebml_el(
            &[0x15, 0x49, 0xA9, 0x66],
            &[
                ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000),
                ebml_el(&[0x44, 0x89], &12000f64.to_be_bytes()),
            ]
            .concat(),
        );
        let tracks = ebml_el(&[0x16, 0x54, 0xAE, 0x6B], &[5u8; 20]);
        let cues = ebml_el(
            &[0x1C, 0x53, 0xBB, 0x6B],
            &[ebml_cue(0, 1000), ebml_cue(5000, 4000), ebml_cue(9000, 7500)].concat(),
        );
        let body = [
            info.clone(),
            tracks.clone(),
            cues,
            ebml_el(&[0x1F, 0x43, 0xB6, 0x75], &[]),
        ]
        .concat();

        let mut f = ebml.clone();
        // Segment ID + unknown size? Let's test known size 10_000 bytes
        f.extend([0x18, 0x53, 0x80, 0x67, 0x01, 0, 0, 0, 0, 0, 0x27, 0x10]);
        f.extend(&body);
        let seg_data_offset = (ebml.len() + 12) as u64;
        let seg_end = seg_data_offset + 10_000;

        // Truncated slice asks for more bytes
        assert!(matches!(
            parse_media_index_probe(&f[..ebml.len() + 25], Some(99_999)),
            SidxProbeParse::NeedMoreBytes(_)
        ));

        let idx = match parse_media_index_probe(&f, Some(99_999)) {
            SidxProbeParse::Complete(i) => i,
            _ => panic!("Expected Complete WebM Cues index"),
        };

        // Reconstructed init header rewrites Segment size to unknown [0x01, 0xFF x7]
        let mut expected_init = ebml.clone();
        expected_init.extend([0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        expected_init.extend(&info);
        expected_init.extend(&tracks);
        assert_eq!(idx.init_bytes, expected_init);
        assert_eq!(idx.segments.len(), 3);
        assert_eq!(idx.segments[0].byte_start, seg_data_offset + 1000);
        assert_eq!(idx.segments[1].byte_start, seg_data_offset + 4000);
        assert_eq!(idx.segments[2].byte_start, seg_data_offset + 7500);

        let sel = select_sidx_byte_range(&idx, 6.2, 10.5).expect("should select clusters 1..=2");
        assert_eq!(sel.byte_start, seg_data_offset + 4000);
        assert_eq!(sel.byte_end_inclusive, seg_end - 1);
        assert!((sel.trim_offset_sec - 1.2).abs() < 0.001);
    }
}
