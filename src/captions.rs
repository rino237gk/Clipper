use crate::config::{SubtitleDisplayMode, SubtitleLang, SubtitleStyleConfig};
use crate::local_video::{run_ffmpeg_cmd_with_progress, FfmpegRunError};
use crate::time_utils::{format_srt_timestamp, parse_srt_timestamp};
use crate::tools::CREATE_NO_WINDOW;
use crate::ytdlp::{kill_process_tree, read_cr_lf_stream, DownloadEvent};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Stdio;
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

pub const WHISPER_WAV_FILENAME: &str = "_clipper_whisper.wav";
pub const WHISPER_OUT_PREFIX: &str = "_clipper_whisper_out";
pub const WHISPER_OUT_JSON: &str = "_clipper_whisper_out.json";
pub const WHISPER_OUT_SRT: &str = "_clipper_whisper_out.srt";

/// Single timed word used for CapCut-style animated captions and SRT reconstruction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimedWord {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Removes temporary Whisper transcription files inside `work_dir`.
pub fn cleanup_whisper_temp_files(work_dir: &Path) {
    for name in [WHISPER_WAV_FILENAME, WHISPER_OUT_JSON, WHISPER_OUT_SRT] {
        let _ = std::fs::remove_file(work_dir.join(name));
    }
}

/// Converts a WebVTT (`.vtt`) transcript—including YouTube rolling auto-captions with inline
/// `<00:01:02.300><c>` tags—into clean, deduplicated SRT without spawning FFmpeg.
pub fn parse_vtt_to_srt(vtt: &str) -> String {
    let normalized = vtt
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");

    #[derive(Clone)]
    struct Cue {
        start: f64,
        end: f64,
        lines: Vec<String>,
    }

    let mut raw_cues: Vec<Cue> = Vec::new();
    let lines_vec: Vec<&str> = normalized.lines().collect();
    let mut i = 0;

    while i < lines_vec.len() {
        let line = lines_vec[i].trim();
        if line.is_empty()
            || line.starts_with("WEBVTT")
            || line.starts_with("Kind:")
            || line.starts_with("Language:")
        {
            i += 1;
            continue;
        }
        if line.starts_with("NOTE") || line.starts_with("STYLE") || line.starts_with("REGION") {
            i += 1;
            while i < lines_vec.len() && !lines_vec[i].trim().is_empty() {
                i += 1;
            }
            continue;
        }

        if let Some((start, end)) = parse_vtt_timing_line(line) {
            i += 1;
            let mut text_lines = Vec::new();
            while i < lines_vec.len() && !lines_vec[i].trim().is_empty() {
                let cleaned = clean_vtt_line(lines_vec[i]);
                if !cleaned.is_empty() {
                    text_lines.push(cleaned);
                }
                i += 1;
            }
            if !text_lines.is_empty() && end > start {
                raw_cues.push(Cue {
                    start,
                    end,
                    lines: text_lines,
                });
            }
        } else {
            i += 1;
        }
    }

    // Deduplicate rolling YouTube auto-caption cues & ultra-short flash cues (<0.05s)
    let mut cleaned_cues: Vec<(f64, f64, String)> = Vec::new();
    let mut last_line_lower = String::new();
    let mut last_full_lower = String::new();

    for cue in raw_cues {
        if cue.end - cue.start < 0.05 {
            continue;
        }
        let mut kept = Vec::new();
        for l in &cue.lines {
            let l_low = l.to_lowercase();
            if l_low != last_line_lower && kept.last().is_none_or(|prev: &String| prev.to_lowercase() != l_low) {
                kept.push(l.clone());
            }
        }
        let text = if kept.is_empty() {
            cue.lines.join(" ")
        } else {
            kept.join(" ")
        };
        let normalized_text = collapse_spaces(&text);
        if normalized_text.is_empty() {
            continue;
        }
        let full_low = normalized_text.to_lowercase();
        if full_low == last_full_lower {
            continue;
        }
        if let Some(last_raw) = cue.lines.last() {
            last_line_lower = last_raw.to_lowercase();
        }
        last_full_lower = full_low;
        cleaned_cues.push((cue.start, cue.end, normalized_text));
    }

    let mut out = String::new();
    for (idx, (start, end, text)) in cleaned_cues.into_iter().enumerate() {
        let _ = writeln!(
            out,
            "{}\n{} --> {}\n{}\n",
            idx + 1,
            format_srt_timestamp(start),
            format_srt_timestamp(end),
            text
        );
    }
    out.trim_end().to_string()
}

fn parse_vtt_timing_line(line: &str) -> Option<(f64, f64)> {
    let (lhs, rhs_full) = line.split_once("-->")?;
    let rhs = rhs_full.split_whitespace().next().unwrap_or("");
    let start = parse_srt_timestamp(lhs)?;
    let end = parse_srt_timestamp(rhs)?;
    Some((start, end))
}

fn clean_vtt_line(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => stripped.push(ch),
            _ => {}
        }
    }
    let decoded = stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&apos;", "'");
    collapse_spaces(&decoded)
}

fn collapse_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Splits an SRT transcript into word-level `TimedWord`s, distributing each cue's duration
/// proportionally by character length (with a 0.06s minimum per word).
pub fn srt_to_timed_words(srt: &str) -> Vec<TimedWord> {
    let normalized = srt
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let mut words = Vec::new();

    for raw_block in normalized.split("\n\n") {
        let lines: Vec<&str> = raw_block
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(arrow_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((cue_start, cue_end)) = parse_vtt_timing_line(lines[arrow_idx]) else {
            continue;
        };
        if cue_end <= cue_start {
            continue;
        }

        let combined = collapse_spaces(&lines[arrow_idx + 1..].join(" "));
        let tokens: Vec<&str> = combined.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        let total_dur = (cue_end - cue_start).max(0.06 * tokens.len() as f64);
        let weights: Vec<usize> = tokens
            .iter()
            .map(|t| t.chars().filter(|c| c.is_alphanumeric()).count().max(2))
            .collect();
        let weight_sum: f64 = weights.iter().sum::<usize>().max(1) as f64;

        let mut cursor = cue_start;
        for (idx, (tok, w)) in tokens.iter().zip(weights.iter()).enumerate() {
            let clean_tok = clean_vtt_line(tok);
            if clean_tok.is_empty() || is_non_speech_artifact(&clean_tok) {
                continue;
            }
            let slice = if idx + 1 == tokens.len() {
                (cue_end - cursor).max(0.06)
            } else {
                (total_dur * (*w as f64 / weight_sum)).max(0.06)
            };
            let end = (cursor + slice).max(cursor + 0.06);
            words.push(TimedWord {
                start: cursor,
                end,
                text: clean_tok,
            });
            cursor = end;
        }
    }

    words
}

/// Parses `whisper-cli -ojf` (token-level `tokens[]`) or legacy `-oj` JSON output into clean
/// word-level `TimedWord`s, merging subword continuations (important for Indonesian affixes),
/// detecting collapsed/incoherent token offsets (e.g. `large-v3-turbo`), and filtering hallucinations.
pub fn parse_whisper_json_words(json_str: &str) -> Vec<TimedWord> {
    let Ok(val) = serde_json::from_str::<Value>(json_str) else {
        return Vec::new();
    };
    let Some(items) = val.get("transcription").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    let mut words: Vec<TimedWord> = Vec::new();

    for item in items {
        let (seg_start, seg_end) = parse_whisper_item_times(item);

        // Path A: Full -ojf JSON with per-token objects
        if let Some(tokens) = item.get("tokens").and_then(|v| v.as_array()) {
            if !tokens.is_empty() {
                let mut raw_words: Vec<RawTokenWord> = Vec::new();
                let mut has_replacement_char = false;
                for tok in tokens {
                    let Some(raw_text) = tok.get("text").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if raw_text.contains('\u{fffd}') {
                        has_replacement_char = true;
                        break;
                    }
                    let has_leading_space = raw_text.starts_with(char::is_whitespace);
                    let trimmed = raw_text.trim();
                    let is_sentence_punct =
                        matches!(trimmed, "." | "," | "!" | "?" | ";" | ":" | "'" | "\"");
                    let is_first = raw_words.is_empty();
                    if trimmed.is_empty()
                        || trimmed.starts_with("[_")
                        || trimmed.starts_with("<|")
                        || (!is_sentence_punct && is_non_speech_artifact(trimmed))
                        || (is_sentence_punct && is_first)
                    {
                        continue;
                    }
                    let (ts, te, has_explicit) = parse_whisper_item_times_raw(tok);
                    let valid_time = has_explicit && (te - ts) >= 0.015;
                    let start_new_word = !is_sentence_punct && (has_leading_space || is_first);
                    push_or_merge_raw_word(
                        &mut raw_words,
                        ts,
                        te,
                        valid_time,
                        trimmed,
                        start_new_word,
                    );
                }

                if !has_replacement_char && !raw_words.is_empty() {
                    if tokens_timings_are_coherent(&raw_words, seg_start, seg_end) {
                        for rw in raw_words {
                            let s = rw.start.max(0.0);
                            let e = rw.end.max(s + 0.06);
                            words.push(TimedWord {
                                start: s,
                                end: e,
                                text: rw.text,
                            });
                        }
                        continue;
                    } else if seg_end > seg_start {
                        let plain_words: Vec<String> =
                            raw_words.into_iter().map(|w| w.text).collect();
                        distribute_segment_words_proportionally(
                            &plain_words,
                            seg_start,
                            seg_end,
                            &mut words,
                        );
                        continue;
                    }
                }
            }
        }

        // Path B: Segment-level fallback (-oj, BPE replacement chars, or collapsed token timings)
        let Some(raw_text) = item.get("text").and_then(|v| v.as_str()) else {
            continue;
        };
        let has_leading_space = raw_text.starts_with(char::is_whitespace);
        let trimmed = raw_text.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("[_")
            || trimmed.starts_with("<|")
            || is_non_speech_artifact(trimmed)
        {
            continue;
        }

        if seg_end <= seg_start && words.is_empty() && seg_start == 0.0 && seg_end == 0.0 {
            continue;
        }
        let clean_end = seg_end.max(seg_start + 0.06);

        if trimmed.contains(char::is_whitespace) {
            let subs: Vec<String> = trimmed
                .split_whitespace()
                .filter(|sub| !is_non_speech_artifact(sub))
                .map(str::to_string)
                .collect();
            if !subs.is_empty() {
                distribute_segment_words_proportionally(&subs, seg_start, clean_end, &mut words);
            }
        } else {
            push_or_merge_word(&mut words, seg_start, clean_end, trimmed, has_leading_space);
        }
    }

    sanitize_and_normalize_timed_words(words)
}

#[derive(Debug, Clone)]
struct RawTokenWord {
    text: String,
    start: f64,
    end: f64,
    valid_time: bool,
}

fn push_or_merge_raw_word(
    words: &mut Vec<RawTokenWord>,
    start: f64,
    end: f64,
    valid_time: bool,
    token: &str,
    starts_with_space: bool,
) {
    let is_punct_only = token.chars().all(|c| c.is_ascii_punctuation());
    if let Some(prev) = words.last_mut() {
        if !starts_with_space || is_punct_only {
            prev.text.push_str(token);
            if valid_time {
                if prev.valid_time {
                    prev.end = prev.end.max(end);
                } else {
                    prev.start = start;
                    prev.end = end;
                    prev.valid_time = true;
                }
            }
            return;
        }
    }
    words.push(RawTokenWord {
        text: token.to_string(),
        start,
        end,
        valid_time,
    });
}

fn tokens_timings_are_coherent(words: &[RawTokenWord], seg_start: f64, seg_end: f64) -> bool {
    if words.is_empty() {
        return false;
    }
    let valid_count = words
        .iter()
        .filter(|w| w.valid_time && (w.end - w.start) >= 0.015)
        .count();
    if valid_count * 2 < words.len() {
        return false;
    }

    let mut prev_start = f64::NEG_INFINITY;
    for w in words {
        if w.start + 0.05 < prev_start {
            return false;
        }
        prev_start = w.start;
        if seg_end > seg_start && (w.start < seg_start - 0.25 || w.end > seg_end + 0.25) {
            return false;
        }
    }

    let seg_dur = seg_end - seg_start;
    if seg_dur > 0.60 {
        let first_s = words.first().map(|w| w.start).unwrap_or(seg_start);
        let last_e = words.last().map(|w| w.end).unwrap_or(first_s);
        if (last_e - first_s) < seg_dur * 0.40 {
            return false;
        }
    }

    true
}

fn distribute_segment_words_proportionally(
    tokens: &[String],
    seg_start: f64,
    seg_end: f64,
    out: &mut Vec<TimedWord>,
) {
    if tokens.is_empty() {
        return;
    }
    let start = seg_start.max(0.0);
    let end_target = seg_end.max(start + 0.06 * tokens.len() as f64);
    let total_dur = end_target - start;
    let weights: Vec<usize> = tokens
        .iter()
        .map(|t| t.chars().filter(|c| c.is_alphanumeric()).count().max(2))
        .collect();
    let weight_sum: f64 = weights.iter().sum::<usize>().max(1) as f64;

    let mut cursor = start;
    let n = tokens.len();
    for (idx, (tok, w)) in tokens.iter().zip(weights.iter()).enumerate() {
        let slice = if idx + 1 == n {
            (end_target - cursor).max(0.06)
        } else {
            (total_dur * (*w as f64 / weight_sum)).max(0.06)
        };
        let word_end = (cursor + slice).max(cursor + 0.06);
        out.push(TimedWord {
            start: cursor,
            end: word_end,
            text: tok.clone(),
        });
        cursor = word_end;
    }
}

fn phrase_norm_token(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// Removes empty/artifact words, deduplicates consecutive repetition-loop hallucinations (>= 3 repeats),
/// and enforces strictly monotonic non-overlapping `[start, end]` timestamps across all words.
pub fn sanitize_and_normalize_timed_words(words: Vec<TimedWord>) -> Vec<TimedWord> {
    let mut clean: Vec<TimedWord> = words
        .into_iter()
        .filter_map(|mut w| {
            w.text = collapse_spaces(&w.text);
            if w.text.is_empty() || is_non_speech_artifact(&w.text) {
                return None;
            }
            if !w.start.is_finite() || w.start < 0.0 {
                w.start = 0.0;
            }
            if !w.end.is_finite() || w.end <= w.start {
                w.end = w.start + 0.06;
            }
            Some(w)
        })
        .collect();

    if clean.is_empty() {
        return clean;
    }

    // Deduplicate consecutive repetition loops (1..=4 word phrases repeated >= 3 times)
    let mut deduped: Vec<TimedWord> = Vec::with_capacity(clean.len());
    let mut i = 0_usize;
    while i < clean.len() {
        let mut matched_span: Option<(usize, usize)> = None;
        for n in 1..=4_usize {
            if i + n * 3 > clean.len() {
                continue;
            }
            let pat: Vec<String> = (0..n).map(|k| phrase_norm_token(&clean[i + k].text)).collect();
            if pat.iter().all(|s| s.is_empty()) {
                continue;
            }
            let mut reps = 1_usize;
            while i + (reps + 1) * n <= clean.len() {
                let same = (0..n).all(|k| {
                    phrase_norm_token(&clean[i + reps * n + k].text) == pat[k]
                });
                if same {
                    reps += 1;
                } else {
                    break;
                }
            }
            if reps >= 3 {
                matched_span = Some((n, reps));
                break;
            }
        }
        if let Some((n, reps)) = matched_span {
            deduped.extend_from_slice(&clean[i..i + n]);
            i += n * reps;
        } else {
            deduped.push(clean[i].clone());
            i += 1;
        }
    }

    clean = deduped;
    clean.sort_by(|a, b| a.start.total_cmp(&b.start));

    // Redistribute any collapsed timestamps sharing virtually identical starts
    let len = clean.len();
    let mut idx = 0_usize;
    let mut prev_end = 0.0_f64;
    while idx < len {
        let base_start = clean[idx].start.max(prev_end);
        clean[idx].start = base_start;

        let mut run_end = idx + 1;
        while run_end < len && clean[run_end].start <= base_start + 0.015 {
            run_end += 1;
        }

        if run_end - idx > 1 {
            let run_len = run_end - idx;
            let max_raw_end = clean[idx..run_end]
                .iter()
                .map(|w| w.end)
                .fold(base_start, f64::max);
            let next_start = clean.get(run_end).map(|w| w.start);
            let target_end = if let Some(ns) = next_start {
                if ns > base_start + 0.02 * run_len as f64 {
                    ns.min(max_raw_end.max(base_start + 0.12 * run_len as f64))
                } else {
                    base_start + 0.08 * run_len as f64
                }
            } else {
                max_raw_end.max(base_start + 0.08 * run_len as f64)
            };

            let weights: Vec<usize> = clean[idx..run_end]
                .iter()
                .map(|w| w.text.chars().filter(|c| c.is_alphanumeric()).count().max(2))
                .collect();
            let weight_sum: f64 = weights.iter().sum::<usize>().max(1) as f64;
            let total_span = (target_end - base_start).max(0.05 * run_len as f64);
            let mut cur = base_start;
            for (offset, wt) in weights.iter().enumerate() {
                let w = &mut clean[idx + offset];
                w.start = cur;
                let slice = if offset + 1 == run_len {
                    (target_end - cur).max(0.05)
                } else {
                    (total_span * (*wt as f64 / weight_sum)).max(0.05)
                };
                w.end = (cur + slice).max(cur + 0.05);
                cur = w.end;
            }
            prev_end = clean[run_end - 1].end;
            idx = run_end;
        } else {
            let next_s = clean.get(idx + 1).map(|w| w.start);
            let mut end = clean[idx].end.max(base_start + 0.06);
            if let Some(ns) = next_s {
                if ns > base_start + 0.04 {
                    end = end.min(ns);
                }
            }
            clean[idx].end = end.max(base_start + 0.05);
            prev_end = clean[idx].end;
            idx += 1;
        }
    }

    clean
}

fn push_or_merge_word(
    words: &mut Vec<TimedWord>,
    start: f64,
    end: f64,
    token: &str,
    starts_with_space: bool,
) {
    let is_punct_only = token.chars().all(|c| c.is_ascii_punctuation());
    if let Some(prev) = words.last_mut() {
        if !starts_with_space || is_punct_only {
            prev.text.push_str(token);
            prev.end = prev.end.max(end);
            return;
        }
    }
    words.push(TimedWord {
        start,
        end: end.max(start + 0.06),
        text: token.to_string(),
    });
}

fn parse_whisper_item_times_raw(item: &Value) -> (f64, f64, bool) {
    if let Some(offsets) = item.get("offsets") {
        let from_ms = offsets.get("from").and_then(|v| v.as_f64());
        let to_ms = offsets.get("to").and_then(|v| v.as_f64());
        if let (Some(f), Some(t)) = (from_ms, to_ms) {
            return ((f / 1000.0).max(0.0), (t / 1000.0).max(0.0), true);
        }
    }
    if let Some(ts) = item.get("timestamps") {
        let from_s = ts
            .get("from")
            .and_then(|v| v.as_str())
            .and_then(parse_srt_timestamp);
        let to_s = ts
            .get("to")
            .and_then(|v| v.as_str())
            .and_then(parse_srt_timestamp);
        if let (Some(f), Some(t)) = (from_s, to_s) {
            return (f.max(0.0), t.max(0.0), true);
        }
    }
    (0.0, 0.0, false)
}

fn parse_whisper_item_times(item: &Value) -> (f64, f64) {
    let (s, e, _) = parse_whisper_item_times_raw(item);
    (s, e)
}

fn is_non_speech_artifact(token: &str) -> bool {
    let t = token.trim();
    if t.is_empty() {
        return true;
    }
    if t.chars().all(|c| matches!(c, '♪' | '♫' | '♬' | '♩' | '*' | '~') || c.is_whitespace()) {
        return true;
    }
    let upper = t.to_ascii_uppercase();
    if (upper.starts_with('[') && upper.ends_with(']'))
        || (upper.starts_with('(') && upper.ends_with(')'))
        || (upper.starts_with('*') && upper.ends_with('*'))
    {
        return matches!(
            upper.as_str(),
            "[BLANK_AUDIO]"
                | "[MUSIC]"
                | "[MUSIK]"
                | "[APPLAUSE]"
                | "[TEPUK TANGAN]"
                | "[LAUGHTER]"
                | "[TAWA]"
                | "[TERTAWA]"
                | "[SILENCE]"
                | "[HENING]"
                | "[DIAM]"
                | "[INAUDIBLE]"
                | "[NOISE]"
                | "[SOUND]"
                | "[SUARA]"
                | "(MUSIC)"
                | "(MUSIK)"
                | "(APPLAUSE)"
                | "(TEPUK TANGAN)"
                | "(LAUGHTER)"
                | "(TAWA)"
                | "(TERTAWA)"
                | "(SILENCE)"
                | "(HENING)"
                | "(SOUND)"
                | "(SUARA)"
                | "(BLANK AUDIO)"
        ) || upper.contains("BLANK_AUDIO")
            || upper.contains("BLANK AUDIO")
            || upper.contains("MUSIC")
            || upper.contains("MUSIK")
            || upper.contains("APPLAUSE")
            || upper.contains("TEPUK TANGAN")
            || upper.contains("LAUGHTER")
            || upper.contains("TERTAWA")
            || upper.contains("SILENCE")
            || upper.contains("HENING")
            || upper.contains("INAUDIBLE")
            || upper.contains("SPEAKING");
    }
    t.chars().all(|c| !c.is_alphanumeric()) && t.chars().all(|c| !matches!(c, '%' | '$' | '+' | '-'))
}

/// Groups `TimedWord`s into readable standard SRT cues (max ~7 words / ~42 chars / 0.6s pause).
pub fn timed_words_to_srt(words: &[TimedWord]) -> String {
    if words.is_empty() {
        return String::new();
    }

    let mut out = String::new();
    let mut cue_idx = 1_usize;
    let mut i = 0_usize;

    while i < words.len() {
        let start = words[i].start;
        let mut end = words[i].end;
        let mut texts = vec![words[i].text.clone()];
        let mut char_len = words[i].text.chars().count();
        let mut j = i + 1;

        while j < words.len() && texts.len() < 7 {
            let pause = words[j].start - end;
            let next_len = char_len + 1 + words[j].text.chars().count();
            let prev_ends_sentence = texts
                .last()
                .is_some_and(|w| w.ends_with('.') || w.ends_with('!') || w.ends_with('?'));
            if pause > 0.60 || next_len > 42 || prev_ends_sentence {
                break;
            }
            end = words[j].end.max(end);
            char_len = next_len;
            texts.push(words[j].text.clone());
            j += 1;
        }

        let _ = writeln!(
            out,
            "{cue_idx}\n{} --> {}\n{}\n",
            format_srt_timestamp(start),
            format_srt_timestamp(end.max(start + 0.1)),
            texts.join(" ")
        );
        cue_idx += 1;
        i = j;
    }

    out.trim_end().to_string()
}

/// Converts `[R, G, B]` into ASS inline color tag format `&H00BBGGRR&`.
pub fn rgb_to_ass_bgr(rgb: [u8; 3]) -> String {
    format!("&H00{:02X}{:02X}{:02X}&", rgb[2], rgb[1], rgb[0])
}

/// Converts `[R, G, B]` into ASS `[V4+ Styles]` color column format `&H00BBGGRR`.
fn rgb_to_ass_style_bgr(rgb: [u8; 3]) -> String {
    format!("&H00{:02X}{:02X}{:02X}", rgb[2], rgb[1], rgb[0])
}

/// Shifts all words by `timing_offset_sec` (clamped at 0.0, dropping entries that end <= 0.0).
pub fn shift_timed_words(words: &[TimedWord], offset_sec: f64) -> Vec<TimedWord> {
    if offset_sec.abs() < 1e-6 {
        return words.to_vec();
    }
    words
        .iter()
        .filter_map(|w| {
            let new_end = w.end + offset_sec;
            if new_end <= 0.01 {
                return None;
            }
            let new_start = (w.start + offset_sec).max(0.0);
            Some(TimedWord {
                start: new_start,
                end: new_end.max(new_start + 0.05),
                text: w.text.clone(),
            })
        })
        .collect()
}

/// Groups words into punchy 2-4 word phrase chunks constrained by character budget and pauses.
pub fn group_words_into_chunks<'a>(words: &'a [TimedWord], max_chars: usize) -> Vec<&'a [TimedWord]> {
    let mut chunks: Vec<&[TimedWord]> = Vec::new();
    let max_c = max_chars.max(10);
    let mut start_idx = 0_usize;
    while start_idx < words.len() {
        let mut end_idx = start_idx + 1;
        let mut char_len = words[start_idx].text.chars().count();

        while end_idx < words.len() && (end_idx - start_idx) < 4 {
            let prev = &words[end_idx - 1];
            let next = &words[end_idx];
            let pause = next.start - prev.end;
            let ends_punct = prev.text.ends_with('.')
                || prev.text.ends_with('!')
                || prev.text.ends_with('?')
                || prev.text.ends_with(',');
            let projected = char_len + 1 + next.text.chars().count();
            if ends_punct || pause > 0.35 || projected > max_c {
                break;
            }
            char_len = projected;
            end_idx += 1;
        }
        chunks.push(&words[start_idx..end_idx]);
        start_idx = end_idx;
    }
    chunks
}

/// Groups words into full sentence cues constrained by line width, max 7 words, and pauses.
fn group_words_into_sentences<'a>(words: &'a [TimedWord], max_chars: usize) -> Vec<&'a [TimedWord]> {
    let mut groups: Vec<&[TimedWord]> = Vec::new();
    let max_c = max_chars.max(18);
    let mut start_idx = 0_usize;
    while start_idx < words.len() {
        let mut end_idx = start_idx + 1;
        let mut char_len = words[start_idx].text.chars().count();
        let mut prev_end = words[start_idx].end;

        while end_idx < words.len() && (end_idx - start_idx) < 7 {
            let prev = &words[end_idx - 1];
            let next = &words[end_idx];
            let pause = next.start - prev_end;
            let next_len = char_len + 1 + next.text.chars().count();
            let prev_ends_sentence =
                prev.text.ends_with('.') || prev.text.ends_with('!') || prev.text.ends_with('?');
            if pause > 0.60 || next_len > max_c || prev_ends_sentence {
                break;
            }
            prev_end = next.end.max(prev_end);
            char_len = next_len;
            end_idx += 1;
        }
        groups.push(&words[start_idx..end_idx]);
        start_idx = end_idx;
    }
    groups
}

/// Builds a customizable ASS subtitle script supporting all 4 reveal modes, custom fonts/colors,
/// box width margins, exact drag positioning (`pos_x_pct`, `pos_y_pct`), and timing shift.
pub fn generate_styled_ass(
    words: &[TimedWord],
    style: &SubtitleStyleConfig,
    vertical: bool,
) -> String {
    let mut clean_style = style.clone();
    clean_style.clamp_fields();

    let (res_x, res_y, default_margin_v) = if vertical {
        (1080, 1920, 340)
    } else {
        (1920, 1080, 75)
    };

    let eff_font_size = if vertical {
        clean_style.font_size as f32
    } else {
        (clean_style.font_size as f32 * 0.82).round().max(24.0)
    };

    let px = ((clean_style.pos_x_pct / 100.0) * res_x as f32).round() as i32;
    let py = ((clean_style.pos_y_pct / 100.0) * res_y as f32).round() as i32;
    let margin_lr = (((100.0 - clean_style.box_width_pct) / 200.0) * res_x as f32)
        .round()
        .clamp(24.0, (res_x as f32) * 0.35) as i32;

    let max_chars_chunk = (((res_x as f32) * (clean_style.box_width_pct / 100.0))
        / (eff_font_size * 0.58))
        .round()
        .clamp(10.0, 42.0) as usize;

    let text_ass = rgb_to_ass_bgr(clean_style.text_color);
    let hi_ass = rgb_to_ass_bgr(clean_style.highlight_color);
    let primary_style_col = rgb_to_ass_style_bgr(clean_style.text_color);
    let secondary_style_col = rgb_to_ass_style_bgr(clean_style.highlight_color);
    let outline_style_col = rgb_to_ass_style_bgr(clean_style.outline_color);
    let bold_flag = if clean_style.bold { -1 } else { 0 };
    let font_sanitized = clean_style.font_name.replace(',', " ");
    let outline_val = format!("{:.1}", clean_style.outline_width);
    let shadow_val = format!("{:.1}", clean_style.shadow_depth);

    let mut out = String::new();
    let _ = writeln!(out, "[Script Info]");
    let _ = writeln!(out, "ScriptType: v4.00+");
    let _ = writeln!(out, "PlayResX: {res_x}");
    let _ = writeln!(out, "PlayResY: {res_y}");
    let _ = writeln!(out, "WrapStyle: 0");
    let _ = writeln!(out, "ScaledBorderAndShadow: yes");
    let _ = writeln!(out);
    let _ = writeln!(out, "[V4+ Styles]");
    let _ = writeln!(
        out,
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
    );
    let _ = writeln!(
        out,
        "Style: CapCut,{font_sanitized},{:.0},{primary_style_col},{secondary_style_col},{outline_style_col},&H96000000,{bold_flag},0,0,0,100,100,0,0,1,{outline_val},{shadow_val},2,{margin_lr},{margin_lr},{default_margin_v},1",
        eff_font_size
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "[Events]");
    let _ = writeln!(
        out,
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    );

    let shifted = sanitize_and_normalize_timed_words(shift_timed_words(
        words,
        clean_style.timing_offset_sec,
    ));
    if shifted.is_empty() {
        return out;
    }

    let pos_tag = format!("{{\\an5\\pos({px},{py})}}");
    let display_word = |raw: &str| -> String {
        if clean_style.uppercase {
            raw.to_uppercase()
        } else {
            raw.to_string()
        }
    };
    let mut prev_emitted_end: f64 = 0.0;

    match clean_style.display_mode {
        SubtitleDisplayMode::PerWord => {
            for idx in 0..shifted.len() {
                let w_start = shifted[idx].start.max(prev_emitted_end).max(0.0);
                let mut w_end = shifted[idx].end;
                if let Some(next_w) = shifted.get(idx + 1) {
                    if next_w.start > w_start + 0.02 {
                        w_end = w_end.min(next_w.start);
                    }
                }
                w_end = w_end.max(w_start + 0.06);
                prev_emitted_end = w_end;
                let escaped = escape_ass_text(&display_word(&shifted[idx].text));
                let line_text = format!(
                    "{pos_tag}{{\\c{hi_ass}\\fscx114\\fscy114\\t(0,75,\\fscx100\\fscy100)}}{escaped}"
                );
                let _ = writeln!(
                    out,
                    "Dialogue: 0,{},{},CapCut,,0,0,0,,{}",
                    format_ass_timestamp(w_start),
                    format_ass_timestamp(w_end),
                    line_text
                );
            }
        }
        SubtitleDisplayMode::KaraokePhrase => {
            let chunks = group_words_into_chunks(&shifted, max_chars_chunk);
            for (chunk_idx, chunk) in chunks.iter().enumerate() {
                let next_chunk_start = chunks
                    .get(chunk_idx + 1)
                    .and_then(|c| c.first())
                    .map(|w| w.start);

                for k in 0..chunk.len() {
                    let w_start = chunk[k].start.max(prev_emitted_end).max(0.0);
                    let mut w_end = if let Some(next_w) = chunk.get(k + 1) {
                        if next_w.start > w_start + 0.02 {
                            next_w.start
                        } else {
                            w_start + 0.04
                        }
                    } else {
                        chunk[k].end
                    };

                    if let Some(next_cs) = next_chunk_start {
                        if k + 1 == chunk.len() && next_cs > w_start + 0.02 {
                            w_end = w_end.min(next_cs);
                        }
                    }
                    w_end = w_end.max(w_start + 0.05);
                    prev_emitted_end = w_end;

                    let tokens: Vec<(String, String)> = chunk
                        .iter()
                        .enumerate()
                        .map(|(j, word)| {
                            let plain = display_word(&word.text);
                            let escaped = escape_ass_text(&plain);
                            let styled = if j == k {
                                format!(
                                    "{{\\c{hi_ass}\\fscx110\\fscy110\\t(0,80,\\fscx100\\fscy100)}}{escaped}"
                                )
                            } else {
                                format!("{{\\c{text_ass}\\fscx100\\fscy100}}{escaped}")
                            };
                            (plain, styled)
                        })
                        .collect();
                    let line_text = format!(
                        "{pos_tag}{}",
                        build_wrapped_ass_tokens(&tokens, max_chars_chunk)
                    );

                    let _ = writeln!(
                        out,
                        "Dialogue: 0,{},{},CapCut,,0,0,0,,{}",
                        format_ass_timestamp(w_start),
                        format_ass_timestamp(w_end),
                        line_text
                    );
                }
            }
        }
        SubtitleDisplayMode::Cumulative => {
            let chunks = group_words_into_chunks(&shifted, max_chars_chunk);
            for (chunk_idx, chunk) in chunks.iter().enumerate() {
                let next_chunk_start = chunks
                    .get(chunk_idx + 1)
                    .and_then(|c| c.first())
                    .map(|w| w.start);

                for k in 0..chunk.len() {
                    let w_start = chunk[k].start.max(prev_emitted_end).max(0.0);
                    let mut w_end = if let Some(next_w) = chunk.get(k + 1) {
                        if next_w.start > w_start + 0.02 {
                            next_w.start
                        } else {
                            w_start + 0.04
                        }
                    } else {
                        chunk[k].end
                    };
                    if let Some(next_cs) = next_chunk_start {
                        if k + 1 == chunk.len() && next_cs > w_start + 0.02 {
                            w_end = w_end.min(next_cs);
                        }
                    }
                    w_end = w_end.max(w_start + 0.05);
                    prev_emitted_end = w_end;

                    let tokens: Vec<(String, String)> = chunk
                        .iter()
                        .take(k + 1)
                        .enumerate()
                        .map(|(j, word)| {
                            let plain = display_word(&word.text);
                            let escaped = escape_ass_text(&plain);
                            let styled = if j == k {
                                format!(
                                    "{{\\c{hi_ass}\\fscx110\\fscy110\\t(0,80,\\fscx100\\fscy100)}}{escaped}"
                                )
                            } else {
                                format!("{{\\c{text_ass}\\fscx100\\fscy100}}{escaped}")
                            };
                            (plain, styled)
                        })
                        .collect();
                    let line_text = format!(
                        "{pos_tag}{}",
                        build_wrapped_ass_tokens(&tokens, max_chars_chunk)
                    );

                    let _ = writeln!(
                        out,
                        "Dialogue: 0,{},{},CapCut,,0,0,0,,{}",
                        format_ass_timestamp(w_start),
                        format_ass_timestamp(w_end),
                        line_text
                    );
                }
            }
        }
        SubtitleDisplayMode::StaticSentence => {
            let groups = group_words_into_sentences(&shifted, max_chars_chunk.saturating_mul(2));
            for (idx, grp) in groups.iter().enumerate() {
                let start = grp
                    .first()
                    .map(|w| w.start)
                    .unwrap_or(0.0)
                    .max(prev_emitted_end)
                    .max(0.0);
                let mut end = grp.last().map(|w| w.end).unwrap_or(start + 0.5);
                if let Some(next_grp) = groups.get(idx + 1) {
                    if let Some(next_first) = next_grp.first() {
                        if next_first.start > start + 0.02 {
                            end = end.min(next_first.start);
                        }
                    }
                }
                end = end.max(start + 0.10);
                prev_emitted_end = end;

                let tokens: Vec<(String, String)> = grp
                    .iter()
                    .map(|w| {
                        let plain = display_word(&w.text);
                        let escaped = escape_ass_text(&plain);
                        (plain, escaped)
                    })
                    .collect();
                let joined = build_wrapped_ass_tokens(&tokens, max_chars_chunk);
                let line_text = format!("{pos_tag}{{\\fad(60,60)\\c{text_ass}}}{joined}");
                let _ = writeln!(
                    out,
                    "Dialogue: 0,{},{},CapCut,,0,0,0,,{}",
                    format_ass_timestamp(start),
                    format_ass_timestamp(end),
                    line_text
                );
            }
        }
    }

    out
}

fn build_wrapped_ass_tokens(tokens: &[(String, String)], max_chars_per_line: usize) -> String {
    let limit = max_chars_per_line.max(10);
    let mut out = String::new();
    let mut line_len = 0_usize;
    for (plain, styled) in tokens {
        let word_len = plain.chars().count();
        if line_len > 0 && line_len + 1 + word_len > limit {
            out.push_str(r"\N");
            line_len = 0;
        } else if line_len > 0 {
            out.push(' ');
            line_len += 1;
        }
        out.push_str(styled);
        line_len += word_len;
    }
    out
}

/// Builds a CapCut-style animated word-highlight ASS subtitle script using default CapCut style.
/// Uses vivid yellow (`&H0000E6FF&`) + pop scale on the currently spoken word inside 2–4 word chunks.
#[cfg(test)]
pub fn generate_capcut_ass(words: &[TimedWord], vertical: bool) -> String {
    let default_capcut = SubtitleStyleConfig {
        font_name: "Arial".to_string(),
        font_size: 72,
        outline_width: if vertical { 6.0 } else { 4.0 },
        box_width_pct: 84.0,
        ..SubtitleStyleConfig::default()
    };
    generate_styled_ass(words, &default_capcut, vertical)
}

fn escape_ass_text(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('{', "(")
        .replace('}', ")")
        .replace('\n', " ")
}

fn format_ass_timestamp(secs: f64) -> String {
    let clamped = if secs.is_finite() && secs > 0.0 {
        secs
    } else {
        0.0
    };
    let total_cs = (clamped * 100.0).round() as u64;
    let cs = total_cs % 100;
    let total_secs = total_cs / 100;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    format!("{hours}:{mins:02}:{s:02}.{cs:02}")
}

/// Computes optimal CPU thread count for Whisper.cpp transcription.
pub fn whisper_optimal_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 12))
        .unwrap_or(4)
}

/// Extracts 16 kHz mono WAV audio via FFmpeg and transcribes `clip_path` locally using
/// `whisper-cli.exe` to obtain word-level timestamps for CapCut-style captions.
#[allow(clippy::too_many_arguments)]
pub async fn transcribe_clip_with_whisper(
    ffmpeg_path: &Path,
    whisper_bin: &Path,
    whisper_model: &Path,
    clip_path: &Path,
    clip_range: Option<(f64, f64)>,
    work_dir: &Path,
    lang: SubtitleLang,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Vec<TimedWord>, FfmpegRunError> {
    transcribe_clip_with_whisper_cuts(
        ffmpeg_path,
        whisper_bin,
        whisper_model,
        clip_path,
        clip_range,
        None,
        work_dir,
        lang,
        expected_dur,
        idx,
        total,
        label,
        event_tx,
        cancel_rx,
    )
    .await
}

/// Extracts 16 kHz mono WAV audio (optionally concatenating edited timeline cut segments)
/// and runs `whisper-cli.exe` with anti-hallucination settings.
#[allow(clippy::too_many_arguments)]
pub async fn transcribe_clip_with_whisper_cuts(
    ffmpeg_path: &Path,
    whisper_bin: &Path,
    whisper_model: &Path,
    clip_path: &Path,
    clip_range: Option<(f64, f64)>,
    cut_ranges: Option<&[(f64, f64)]>,
    work_dir: &Path,
    lang: SubtitleLang,
    expected_dur: Option<f64>,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Vec<TimedWord>, FfmpegRunError> {
    cleanup_whisper_temp_files(work_dir);

    let wav_path = work_dir.join(WHISPER_WAV_FILENAME);
    let mut wav_args = vec![
        "-y".to_string(),
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
    ];

    let active_cuts: Vec<(f64, f64)> = cut_ranges
        .unwrap_or(&[])
        .iter()
        .copied()
        .filter(|(s, e)| *e > *s + 0.04)
        .collect();

    if !active_cuts.is_empty() {
        wav_args.extend(["-i".to_string(), clip_path.display().to_string()]);
        let fc = if active_cuts.len() == 1 {
            let (s, e) = active_cuts[0];
            format!(
                "[0:a]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS,highpass=f=80,lowpass=f=7600[aout]",
                s.max(0.0),
                e.max(s + 0.05)
            )
        } else {
            let n = active_cuts.len();
            let split_outs: String = (0..n).map(|i| format!("[as{i}]")).collect();
            let mut chains = vec![format!("[0:a]asplit={n}{split_outs}")];
            let mut concat_in = String::new();
            for (i, (s, e)) in active_cuts.iter().enumerate() {
                chains.push(format!(
                    "[as{i}]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS[ac{i}]",
                    s.max(0.0),
                    e.max(s + 0.05)
                ));
                concat_in.push_str(&format!("[ac{i}]"));
            }
            chains.push(format!("{concat_in}concat=n={n}:v=0:a=1[acat]"));
            chains.push("[acat]highpass=f=80,lowpass=f=7600[aout]".to_string());
            chains.join(";")
        };
        wav_args.extend([
            "-vn".to_string(),
            "-filter_complex".to_string(),
            fc,
            "-map".to_string(),
            "[aout]".to_string(),
            "-ar".to_string(),
            "16000".to_string(),
            "-ac".to_string(),
            "1".to_string(),
            "-c:a".to_string(),
            "pcm_s16le".to_string(),
            wav_path.display().to_string(),
        ]);
    } else {
        if let Some((start, dur)) = clip_range {
            wav_args.push("-ss".to_string());
            wav_args.push(format!("{:.3}", start.max(0.0)));
            wav_args.push("-t".to_string());
            wav_args.push(format!("{:.3}", dur.max(0.1)));
        }
        wav_args.extend([
            "-i".to_string(),
            clip_path.display().to_string(),
            "-vn".to_string(),
            "-af".to_string(),
            "highpass=f=80,lowpass=f=7600".to_string(),
            "-ar".to_string(),
            "16000".to_string(),
            "-ac".to_string(),
            "1".to_string(),
            "-c:a".to_string(),
            "pcm_s16le".to_string(),
            wav_path.display().to_string(),
        ]);
    }

    run_ffmpeg_cmd_with_progress(
        ffmpeg_path,
        &wav_args,
        Some(work_dir),
        expected_dur,
        idx,
        total,
        &format!("{label} (ekstrak audio)"),
        event_tx,
        cancel_rx,
    )
    .await?;

    let _ = event_tx.send(DownloadEvent::Log(format!(
        "AI Caption (Whisper): mentranskrip \"{label}\" ({})...",
        lang.label()
    )));

    let threads = whisper_optimal_threads().to_string();
    let build_whisper_args = |strict_flags: bool| -> Vec<String> {
        let mut a = vec![
            "-m".to_string(),
            whisper_model.display().to_string(),
            "-f".to_string(),
            WHISPER_WAV_FILENAME.to_string(),
            "-l".to_string(),
            lang.whisper_code().to_string(),
            "-t".to_string(),
            threads.clone(),
            "-bs".to_string(),
            "2".to_string(),
            "-bo".to_string(),
            "2".to_string(),
        ];
        if strict_flags {
            a.extend([
                "-mc".to_string(),
                "0".to_string(),
                "-sow".to_string(),
                "-et".to_string(),
                "2.4".to_string(),
            ]);
        }
        a.extend([
            "-ojf".to_string(),
            "-osrt".to_string(),
            "-of".to_string(),
            WHISPER_OUT_PREFIX.to_string(),
            "-pp".to_string(),
        ]);
        a
    };

    let args = build_whisper_args(true);
    let (ok, last_logs) = run_whisper_cli_once(
        whisper_bin,
        &args,
        work_dir,
        idx,
        total,
        label,
        event_tx,
        cancel_rx,
    )
    .await?;

    if !ok {
        let joined = last_logs.join(" ").to_ascii_lowercase();
        let unknown_flag = joined.contains("unknown argument") || joined.contains("error: unknown");
        let fallback_ok = if unknown_flag {
            let _ = event_tx.send(DownloadEvent::Log(
                "Whisper CLI menolak flag tambahan, mencoba ulang dengan mode standar...".to_string(),
            ));
            let compat_args = build_whisper_args(false);
            let (ok2, logs2) = run_whisper_cli_once(
                whisper_bin,
                &compat_args,
                work_dir,
                idx,
                total,
                label,
                event_tx,
                cancel_rx,
            )
            .await?;
            if !ok2 {
                cleanup_whisper_temp_files(work_dir);
                let detail = logs2
                    .last()
                    .map(|s| format!(" ({s})"))
                    .unwrap_or_default();
                return Err(FfmpegRunError::Failed(format!(
                    "Whisper AI gagal mentranskrip audio klip{detail}."
                )));
            }
            true
        } else {
            false
        };
        if !fallback_ok {
            cleanup_whisper_temp_files(work_dir);
            let detail = last_logs
                .last()
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            return Err(FfmpegRunError::Failed(format!(
                "Whisper AI gagal mentranskrip audio klip{detail}."
            )));
        }
    }

    let json_path = work_dir.join(WHISPER_OUT_JSON);
    let srt_path = work_dir.join(WHISPER_OUT_SRT);

    let mut words = if let Ok(json_txt) = std::fs::read_to_string(&json_path) {
        parse_whisper_json_words(&json_txt)
    } else {
        Vec::new()
    };

    if words.is_empty() {
        if let Ok(srt_txt) = std::fs::read_to_string(&srt_path) {
            words = sanitize_and_normalize_timed_words(srt_to_timed_words(&srt_txt));
        }
    }

    cleanup_whisper_temp_files(work_dir);
    Ok(words)
}

#[allow(clippy::too_many_arguments)]
async fn run_whisper_cli_once(
    whisper_bin: &Path,
    args: &[String],
    work_dir: &Path,
    idx: usize,
    total: usize,
    label: &str,
    event_tx: &mpsc::UnboundedSender<DownloadEvent>,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<(bool, Vec<String>), FfmpegRunError> {
    let _ = event_tx.send(DownloadEvent::Log(format!(
        "> \"{}\" {}",
        whisper_bin.display(),
        args.join(" ")
    )));

    let mut cmd = Command::new(whisper_bin);
    cmd.args(args)
        .current_dir(work_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            cleanup_whisper_temp_files(work_dir);
            return Err(FfmpegRunError::Failed(format!(
                "Gagal menjalankan whisper-cli: {e}"
            )));
        }
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (line_tx, mut line_rx) = mpsc::unbounded_channel::<String>();

    if let Some(out) = stdout {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            read_cr_lf_stream(out, tx).await;
        });
    }
    if let Some(err) = stderr {
        let tx = line_tx.clone();
        tokio::spawn(async move {
            read_cr_lf_stream(err, tx).await;
        });
    }
    drop(line_tx);

    let mut cancelled = false;
    let mut last_logs: Vec<String> = Vec::new();
    loop {
        tokio::select! {
            _ = &mut *cancel_rx => {
                cancelled = true;
                kill_process_tree(&mut child).await;
                break;
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    Some(line) => {
                        if let Some(pct) = parse_whisper_progress_line(&line) {
                            let _ = event_tx.send(DownloadEvent::Progress {
                                index: idx,
                                total,
                                label: format!("{label} (AI Caption)"),
                                percent: Some(pct),
                                speed: Some("Whisper AI".to_string()),
                                eta: None,
                                eta_secs: None,
                            });
                        }
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            if last_logs.len() >= 12 {
                                last_logs.remove(0);
                            }
                            last_logs.push(trimmed.to_string());
                            let _ = event_tx.send(DownloadEvent::Log(line));
                        }
                    }
                    None => break,
                }
            }
        }
    }

    if cancelled {
        cleanup_whisper_temp_files(work_dir);
        return Err(FfmpegRunError::Cancelled);
    }

    let status = match child.wait().await {
        Ok(s) => s,
        Err(e) => {
            cleanup_whisper_temp_files(work_dir);
            return Err(FfmpegRunError::Failed(format!(
                "Proses Whisper AI terganggu: {e}"
            )));
        }
    };

    Ok((status.success(), last_logs))
}

fn parse_whisper_progress_line(line: &str) -> Option<f32> {
    let idx = line.find("progress =")?;
    let after = line[idx + 10..].trim();
    let num_str = after.split('%').next()?.trim();
    let val = num_str.parse::<f32>().ok()?;
    Some(val.clamp(0.0, 100.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_vtt_to_srt_youtube_rolling() {
        let vtt = "\u{feff}WEBVTT
Kind: captions
Language: id

00:00:01.000 --> 00:00:02.500 align:start position:0%
halo<00:00:01.400><c> semua</c><00:00:01.800><c> teman</c>

00:00:02.500 --> 00:00:02.510
flash cue

00:00:02.520 --> 00:00:04.200
halo semua teman
selamat datang &amp; semangat
";
        let srt = parse_vtt_to_srt(vtt);
        assert!(srt.contains("1\n00:00:01,000 --> 00:00:02,500\nhalo semua teman"));
        assert!(!srt.contains("flash cue"));
        assert!(srt.contains("selamat datang & semangat"));
    }

    #[test]
    fn test_srt_to_timed_words_proportional() {
        let srt = "1\n00:00:01,000 --> 00:00:04,000\nHalo dunia luar biasa\n";
        let words = srt_to_timed_words(srt);
        assert_eq!(words.len(), 4);
        assert_eq!(words[0].text, "Halo");
        assert!((words[0].start - 1.0).abs() < 0.001);
        assert!(words.last().unwrap().end >= 3.9);
    }

    #[test]
    fn test_parse_whisper_json_words_subword_and_artifact() {
        let json = r#"{
            "transcription": [
                {"offsets": {"from": 0, "to": 500}, "text": " [BLANK_AUDIO]"},
                {"offsets": {"from": 600, "to": 900}, "text": " Halo"},
                {"offsets": {"from": 900, "to": 1200}, "text": " semua"},
                {"offsets": {"from": 1200, "to": 1500}, "text": "nya!"}
            ]
        }"#;
        let words = parse_whisper_json_words(json);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Halo");
        assert_eq!(words[1].text, "semuanya!");
        assert!((words[1].end - 1.5).abs() < 0.01);
    }

    #[test]
    fn test_timed_words_to_srt_grouping() {
        let words = vec![
            TimedWord { start: 0.2, end: 0.6, text: "Ini".into() },
            TimedWord { start: 0.6, end: 1.0, text: "contoh.".into() },
            TimedWord { start: 1.8, end: 2.3, text: "Kalimat".into() },
            TimedWord { start: 2.3, end: 2.8, text: "baru".into() },
        ];
        let srt = timed_words_to_srt(&words);
        assert!(srt.contains("1\n00:00:00,200 --> 00:00:01,000\nIni contoh."));
        assert!(srt.contains("2\n00:00:01,800 --> 00:00:02,800\nKalimat baru"));
    }

    #[test]
    fn test_generate_capcut_ass_vertical_and_horizontal() {
        let words = vec![
            TimedWord { start: 0.5, end: 0.9, text: "Main".into() },
            TimedWord { start: 0.9, end: 1.4, text: "game".into() },
            TimedWord { start: 1.4, end: 1.9, text: "seru!".into() },
        ];

        let vert = generate_capcut_ass(&words, true);
        assert!(vert.contains("PlayResX: 1080"));
        assert!(vert.contains("PlayResY: 1920"));
        assert!(vert.contains("MarginV=340") || vert.contains(",340,1"));
        assert!(vert.contains("&H0000E6FF&"));
        assert!(vert.contains("MAIN"));
        assert!(vert.contains("SERU!"));

        let horiz = generate_capcut_ass(&words, false);
        assert!(horiz.contains("PlayResX: 1920"));
        assert!(horiz.contains("PlayResY: 1080"));
        assert!(horiz.contains(",75,1"));
    }

    #[test]
    fn test_parse_whisper_ojf_tokens_indonesian() {
        let json = r#"{
            "transcription": [
                {
                    "offsets": {"from": 1000, "to": 3200},
                    "text": " Mari kita memecahkan misteri!",
                    "tokens": [
                        {"text": "[_BEG_]", "offsets": {"from": 1000, "to": 1000}},
                        {"text": " Mari", "offsets": {"from": 1000, "to": 1350}},
                        {"text": " kita", "offsets": {"from": 1350, "to": 1700}},
                        {"text": " mem", "offsets": {"from": 1700, "to": 1950}},
                        {"text": "ecah", "offsets": {"from": 1950, "to": 2250}},
                        {"text": "kan", "offsets": {"from": 2250, "to": 2500}},
                        {"text": " misteri", "offsets": {"from": 2500, "to": 3100}},
                        {"text": "!", "offsets": {"from": 3100, "to": 3200}},
                        {"text": "[_TT_160]", "offsets": {"from": 3200, "to": 3200}}
                    ]
                }
            ]
        }"#;
        let words = parse_whisper_json_words(json);
        assert_eq!(words.len(), 4);
        assert_eq!(words[0].text, "Mari");
        assert_eq!(words[1].text, "kita");
        assert_eq!(words[2].text, "memecahkan");
        assert!((words[2].start - 1.70).abs() < 0.01);
        assert!((words[2].end - 2.50).abs() < 0.01);
        assert_eq!(words[3].text, "misteri!");
    }

    #[test]
    fn test_whisper_optimal_threads() {
        let t = whisper_optimal_threads();
        assert!((2..=12).contains(&t));
    }

    #[test]
    fn test_generate_styled_ass_modes_colors_pos_and_timing() {
        let words = vec![
            TimedWord { start: 1.0, end: 1.5, text: "Halo".into() },
            TimedWord { start: 1.5, end: 2.0, text: "semua".into() },
            TimedWord { start: 2.0, end: 2.6, text: "teman!".into() },
        ];

        // Custom RGB -> BGR color + drag pos + timing offset
        let mut style = SubtitleStyleConfig::from_preset(crate::config::SubtitleStylePreset::WordPop);
        style.highlight_color = [255, 80, 16]; // -> BGR 10 50 FF
        style.pos_x_pct = 25.0;
        style.pos_y_pct = 50.0;
        style.timing_offset_sec = -0.25;
        let per_word = generate_styled_ass(&words, &style, true);
        assert!(per_word.contains("&H001050FF&"));
        assert!(per_word.contains("\\an5\\pos(270,960)"));
        // 1.0 - 0.25 = 0.75s -> 0:00:00.75
        assert!(per_word.contains("0:00:00.75"));

        // Cumulative mode builds 1 -> 1 2 -> 1 2 3
        style.display_mode = SubtitleDisplayMode::Cumulative;
        style.uppercase = false;
        let cumul = generate_styled_ass(&words, &style, true);
        let dialogue_lines: Vec<&str> = cumul.lines().filter(|l| l.starts_with("Dialogue:")).collect();
        assert_eq!(dialogue_lines.len(), 3);
        assert!(!dialogue_lines[0].contains("semua"));
        assert!(dialogue_lines[2].contains("Halo") && dialogue_lines[2].contains("teman!"));

        // StaticSentence merges words into one cue
        style.display_mode = SubtitleDisplayMode::StaticSentence;
        let stat = generate_styled_ass(&words, &style, false);
        let stat_lines: Vec<&str> = stat.lines().filter(|l| l.starts_with("Dialogue:")).collect();
        assert_eq!(stat_lines.len(), 1);
        assert!(stat_lines[0].contains("Halo semua teman!"));
    }

    #[test]
    fn test_parse_whisper_ojf_degenerate_turbo_tokens_fallback() {
        let json = r#"{
            "transcription": [
                {
                    "offsets": {"from": 1000, "to": 4000},
                    "text": " Ini contoh kalimat panjang sekali",
                    "tokens": [
                        {"text": " Ini", "offsets": {"from": 1000, "to": 1000}},
                        {"text": " contoh", "offsets": {"from": 1000, "to": 1000}},
                        {"text": " kalimat", "offsets": {"from": 1000, "to": 1000}},
                        {"text": " panjang", "offsets": {"from": 1000, "to": 1000}},
                        {"text": " sekali", "offsets": {"from": 1000, "to": 1000}}
                    ]
                }
            ]
        }"#;
        let words = parse_whisper_json_words(json);
        assert_eq!(words.len(), 5);
        assert_eq!(words[0].text, "Ini");
        assert_eq!(words[4].text, "sekali");
        assert!((words[0].start - 1.0).abs() < 0.05);
        // Should spread across the full 1.0..4.0s window instead of cramming at 1.0s
        assert!(words[4].end >= 3.8);
        for w in words.windows(2) {
            assert!(w[0].end <= w[1].start + 1e-6);
        }
    }

    #[test]
    fn test_parse_whisper_dedup_hallucination_and_artifacts() {
        let json = r#"{
            "transcription": [
                {"offsets": {"from": 0, "to": 800}, "text": " [Musik]"},
                {"offsets": {"from": 800, "to": 1200}, "text": " Terima"},
                {"offsets": {"from": 1200, "to": 1600}, "text": " kasih."},
                {"offsets": {"from": 1600, "to": 2000}, "text": " Terima"},
                {"offsets": {"from": 2000, "to": 2400}, "text": " kasih."},
                {"offsets": {"from": 2400, "to": 2800}, "text": " Terima"},
                {"offsets": {"from": 2800, "to": 3200}, "text": " kasih."},
                {"offsets": {"from": 3200, "to": 3600}, "text": " [Tawa]"},
                {"offsets": {"from": 3600, "to": 4200}, "text": " Mantap"}
            ]
        }"#;
        let words = parse_whisper_json_words(json);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["Terima", "kasih.", "Mantap"]);
    }

    #[test]
    fn test_generate_styled_ass_no_overlapping_dialogues_and_wraps_long_lines() {
        let words = vec![
            TimedWord { start: 1.0, end: 2.5, text: "Kalimat".into() },
            TimedWord { start: 1.2, end: 2.6, text: "superpanjang".into() },
            TimedWord { start: 1.4, end: 2.7, text: "sekali".into() },
            TimedWord { start: 1.6, end: 3.0, text: "banget".into() },
        ];
        let mut style = SubtitleStyleConfig::from_preset(crate::config::SubtitleStylePreset::TikTokViral);
        style.box_width_pct = 45.0;
        style.font_size = 76;
        style.uppercase = false;
        let ass = generate_styled_ass(&words, &style, true);
        assert!(ass.contains("WrapStyle: 0"));

        let dialogues: Vec<(f64, f64)> = ass
            .lines()
            .filter_map(|line| {
                let rest = line.strip_prefix("Dialogue: 0,")?;
                let mut parts = rest.split(',');
                let s = crate::time_utils::parse_srt_timestamp(parts.next()?)?;
                let e = crate::time_utils::parse_srt_timestamp(parts.next()?)?;
                Some((s, e))
            })
            .collect();
        assert_eq!(dialogues.len(), 4);
        for pair in dialogues.windows(2) {
            assert!(
                pair[0].1 <= pair[1].0 + 0.015,
                "overlapping ASS dialogues: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }

        // StaticSentence wraps multi-word sentence onto multiple lines via \N
        style.display_mode = SubtitleDisplayMode::StaticSentence;
        let wrapped_ass = generate_styled_ass(&words, &style, true);
        assert!(wrapped_ass.contains(r"\N"));
    }
}
