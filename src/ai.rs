use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_llama;
use rustc_hash::FxHashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::{DecodeOptions, EncodeOptions};

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub tier_label: &'static str,
    pub size_label: &'static str,
    pub approx_bytes: u64,
    pub gguf_url: &'static str,
    pub gguf_file: &'static str,
    pub tokenizer_url: &'static str,
    pub prompt_style: PromptStyle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStyle {
    ChatML,
}

/// Single free, ungated, Apache-2.0 local AI model verified HTTP 200 on Hugging Face.
pub const MODELS: [ModelSpec; 1] = [ModelSpec {
    id: "smollm2-360m",
    display_name: "SmolLM2 360M",
    tier_label: "Ultra-Fast",
    size_label: "260 MB",
    approx_bytes: 272_800_000,
    gguf_url: "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf",
    gguf_file: "SmolLM2-360M-Instruct-Q4_K_M.gguf",
    tokenizer_url: "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json",
    prompt_style: PromptStyle::ChatML,
}];

pub fn find_model(id: &str) -> Option<&'static ModelSpec> {
    MODELS.iter().find(|m| m.id == id)
}

pub fn models_root_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("FileSorter").join("models");
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home).join(".file-sorter").join("models");
    }
    PathBuf::from("models")
}

pub fn model_dir(spec: &ModelSpec) -> PathBuf {
    models_root_dir().join(spec.id)
}

pub fn model_gguf_path(spec: &ModelSpec) -> PathBuf {
    model_dir(spec).join(spec.gguf_file)
}

pub fn model_tokenizer_path(spec: &ModelSpec) -> PathBuf {
    model_dir(spec).join("tokenizer.json")
}

pub fn is_model_installed(spec: &ModelSpec) -> bool {
    let gguf = model_gguf_path(spec);
    let tok = model_tokenizer_path(spec);
    gguf.is_file()
        && tok.is_file()
        && fs::metadata(&gguf).map(|m| m.len() > 1024 * 1024).unwrap_or(false)
        && fs::metadata(&tok).map(|m| m.len() > 1024).unwrap_or(false)
}

pub fn delete_model(spec: &ModelSpec) -> Result<(), String> {
    let dir = model_dir(spec);
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| format!("Failed to delete {}: {e}", spec.display_name))?;
    }
    Ok(())
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub model_id: &'static str,
    pub downloaded: u64,
    pub total: u64,
    pub speed_mbps: f32,
    pub stage: &'static str,
}

/// Downloads tokenizer + GGUF model atomically using `.part` files with live progress.
pub fn download_model<F>(
    spec: &'static ModelSpec,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(DownloadProgress),
{
    let dir = model_dir(spec);
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create model folder: {e}"))?;

    let tok_dest = model_tokenizer_path(spec);
    if !tok_dest.is_file() {
        download_file(
            spec.tokenizer_url,
            &tok_dest,
            spec.id,
            "Downloading tokenizer",
            0,
            spec.approx_bytes,
            &cancel,
            &mut on_progress,
        )?;
    }

    let tok_size = fs::metadata(&tok_dest).map(|m| m.len()).unwrap_or(0);
    let gguf_dest = model_gguf_path(spec);
    download_file(
        spec.gguf_url,
        &gguf_dest,
        spec.id,
        "Downloading model",
        tok_size,
        spec.approx_bytes,
        &cancel,
        &mut on_progress,
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn download_file<F>(
    url: &str,
    dest: &Path,
    model_id: &'static str,
    stage: &'static str,
    offset_bytes: u64,
    approx_total: u64,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<(), String>
where
    F: FnMut(DownloadProgress),
{
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));

    let tls_config = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .build();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(tls_config)
        .build()
        .into();

    let mut response = agent
        .get(url)
        .call()
        .map_err(|e| format!("Download failed: {e}"))?;

    let content_len = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let total = (offset_bytes + content_len).max(approx_total);

    let mut file = File::create(&part).map_err(|e| format!("Could not write file: {e}"))?;
    let mut reader = response.body_mut().as_reader();
    let mut buf = vec![0u8; 64 * 1024];
    let mut written = 0u64;
    let started = Instant::now();
    let mut last_emit = Instant::now();

    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(file);
            let _ = fs::remove_file(&part);
            return Err("Download cancelled.".to_string());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Network read error: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("Disk write error: {e}"))?;
        written += n as u64;

        if last_emit.elapsed().as_millis() >= 80 {
            let secs = started.elapsed().as_secs_f32().max(0.05);
            let speed_mbps = (written as f32 / (1024.0 * 1024.0)) / secs;
            on_progress(DownloadProgress {
                model_id,
                downloaded: offset_bytes + written,
                total,
                speed_mbps,
                stage,
            });
            last_emit = Instant::now();
        }
    }

    file.flush().map_err(|e| format!("Flush failed: {e}"))?;
    drop(file);

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&part, dest).map_err(|e| format!("Finalize download failed: {e}"))?;

    let secs = started.elapsed().as_secs_f32().max(0.05);
    let speed_mbps = (written as f32 / (1024.0 * 1024.0)) / secs;
    on_progress(DownloadProgress {
        model_id,
        downloaded: offset_bytes + written,
        total: (offset_bytes + written).max(total),
        speed_mbps,
        stage,
    });
    Ok(())
}

pub struct LocalAiEngine {
    pub spec: &'static ModelSpec,
    device: Device,
    weights: quantized_llama::ModelWeights,
    tokenizer: tokenizers::Tokenizer,
    eos_token_ids: Vec<u32>,
    /// Pre-computed first-token IDs for each canonical category (single forward-pass logit scoring!).
    canonical_token_ids: Vec<(&'static str, u32)>,
    cache: FxHashMap<String, Option<(String, String)>>,
    pub classified_count: usize,
    pub cache_hits: usize,
}

impl LocalAiEngine {
    pub fn load(spec: &'static ModelSpec) -> Result<Self, String> {
        let gguf_path = model_gguf_path(spec);
        let tok_path = model_tokenizer_path(spec);
        if !is_model_installed(spec) {
            return Err(format!("{} is not downloaded yet.", spec.display_name));
        }

        let device = Device::Cpu;
        let tokenizer = tokenizers::from_file(&tok_path)
            .map_err(|e| format!("Failed to load tokenizer: {e}"))?;

        let mut file =
            File::open(&gguf_path).map_err(|e| format!("Failed to open GGUF model: {e}"))?;
        let content = gguf_file::Content::read(&mut file)
            .map_err(|e| format!("Failed to parse GGUF header: {e}"))?;

        let weights = quantized_llama::ModelWeights::from_gguf(content, &mut file, &device)
            .map_err(|e| format!("Failed to load Llama GGUF weights: {e}"))?;

        let mut eos_token_ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>", "</s>"] {
            if let Some(id) = tokenizer.token_to_id(tok) {
                eos_token_ids.push(id);
            }
        }

        // Pre-resolve the first token ID for each canonical category label.
        // We skip labels whose first token collides to guarantee unambiguous 1-pass scoring.
        let mut canonical_token_ids = Vec::with_capacity(crate::classifier::CANONICAL_CATEGORIES.len());
        let mut seen_ids = Vec::with_capacity(crate::classifier::CANONICAL_CATEGORIES.len());
        for &cat in crate::classifier::CANONICAL_CATEGORIES {
            if let Ok(encs) = tokenizer.encode(cat, &EncodeOptions::default()).wait() {
                if let Some(&first_id) = encs.first().and_then(|e| e.ids().first()) {
                    if !seen_ids.contains(&first_id) {
                        seen_ids.push(first_id);
                        canonical_token_ids.push((cat, first_id));
                    }
                }
            }
        }

        Ok(Self {
            spec,
            device,
            weights,
            tokenizer,
            eos_token_ids,
            canonical_token_ids,
            cache: FxHashMap::default(),
            classified_count: 0,
            cache_hits: 0,
        })
    }

    /// Single-forward-pass **prior-calibrated constrained logit classifier**.
    /// Restricts candidates to extension-compatible categories (so a `.png` can NEVER be sent to
    /// `Archives`!) and subtracts null-prompt logits (Contextual Calibration) to eliminate small-LLM
    /// label-frequency bias. Zero autoregressive decoding, zero hallucinated folder names.
    pub fn score_canonical_category(
        &mut self,
        file_name: &str,
        ext_lower: &str,
        snippet: Option<&str>,
    ) -> Option<(&'static str, f32)> {
        let sig = format!("clog2::{ext_lower}::{}", signature_key(file_name, ext_lower, snippet));
        if let Some(cached) = self.cache.get(&sig) {
            self.cache_hits += 1;
            return cached.as_ref().map(|(cat, conf_str)| {
                let c = crate::classifier::normalize_to_canonical(cat);
                let conf = conf_str.parse::<f32>().unwrap_or(0.6);
                (c, conf)
            });
        }

        let allowed = crate::classifier::compatible_categories(ext_lower);
        let cands: Vec<(&'static str, u32)> = self
            .canonical_token_ids
            .iter()
            .copied()
            .filter(|(cat, _)| allowed.contains(cat))
            .collect();
        if cands.len() < 2 {
            self.classified_count += 1;
            self.cache.insert(sig, None);
            return None;
        }

        let options = allowed.join(", ");
        let prompt = build_calibrated_logit_prompt(&options, file_name, ext_lower, snippet);
        let file_logits = self.forward_last_logits(&prompt).ok()?;

        // Cache the null-prompt baseline logits once per candidate list (eliminates label bias!).
        let null_sig = format!("null_prior::{options}");
        let prior_vals: Vec<f32> = if let Some(Some((_, raw_csv))) = self.cache.get(&null_sig) {
            raw_csv
                .split(',')
                .filter_map(|s| s.parse::<f32>().ok())
                .collect()
        } else {
            let null_prompt = build_calibrated_logit_prompt(&options, "document", ext_lower, None);
            let nl = self.forward_last_logits(&null_prompt).ok()?;
            let vals: Vec<f32> = cands
                .iter()
                .map(|&(_, id)| nl.get(id as usize).copied().unwrap_or(0.0))
                .collect();
            let csv = vals
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",");
            self.cache.insert(null_sig, Some((String::new(), csv)));
            vals
        };

        let mut best_cat = "Other";
        let mut best_score = f32::NEG_INFINITY;
        let mut second_score = f32::NEG_INFINITY;
        let mut scores: Vec<(&'static str, f32)> = Vec::with_capacity(cands.len());

        for (i, &(cat, tok_id)) in cands.iter().enumerate() {
            let raw = file_logits.get(tok_id as usize).copied().unwrap_or(f32::NEG_INFINITY);
            let prior = prior_vals.get(i).copied().unwrap_or(0.0);
            let calibrated = raw - prior;
            scores.push((cat, calibrated));
            if calibrated > best_score {
                second_score = best_score;
                best_score = calibrated;
                best_cat = cat;
            } else if calibrated > second_score {
                second_score = calibrated;
            }
        }
        if scores.is_empty() {
            self.classified_count += 1;
            self.cache.insert(sig, None);
            return None;
        }

        let mut exp_sum = 0.0f32;
        for &(_, v) in &scores {
            exp_sum += (v - best_score).exp();
        }
        let prob = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
        let margin = best_score - second_score;

        // Require high calibrated confidence + clear margin so uncertain small-LLM guesses fall back safely.
        let result = if best_cat != "Other" && prob >= 0.48 && margin >= 0.70 {
            Some((best_cat, prob))
        } else {
            None
        };

        self.classified_count += 1;
        self.cache.insert(
            sig,
            result.map(|(c, p)| (c.to_string(), format!("{p:.3}"))),
        );
        result
    }

    /// Single-forward-pass constrained subfolder picker inside an already-chosen canonical category.
    pub fn score_canonical_subfolder(
        &mut self,
        file_name: &str,
        ext_lower: &str,
        category: &str,
        snippet: Option<&str>,
    ) -> Option<&'static str> {
        let allowed = crate::classifier::canonical_subfolders(category);
        if allowed.len() <= 1 {
            return allowed.first().copied();
        }

        let sig = format!("slog::{category}::{}", signature_key(file_name, ext_lower, snippet));
        if let Some(cached) = self.cache.get(&sig) {
            self.cache_hits += 1;
            return cached
                .as_ref()
                .and_then(|(_, sub)| allowed.iter().copied().find(|&s| s == sub));
        }

        let mut cand_ids: Vec<(&'static str, u32)> = Vec::with_capacity(allowed.len());
        let mut seen = Vec::with_capacity(allowed.len());
        for &sub in allowed {
            if sub == "General" {
                continue;
            }
            if let Ok(encs) = self.tokenizer.encode(sub, &EncodeOptions::default()).wait() {
                if let Some(&id) = encs.first().and_then(|e| e.ids().first()) {
                    if !seen.contains(&id) {
                        seen.push(id);
                        cand_ids.push((sub, id));
                    }
                }
            }
        }
        if cand_ids.is_empty() {
            return Some("General");
        }

        let prompt = build_subfolder_logit_prompt(file_name, ext_lower, category, allowed, snippet);
        let logits_vec = self.forward_last_logits(&prompt).ok()?;

        let mut best_sub = "General";
        let mut best_logit = f32::NEG_INFINITY;
        let mut second_logit = f32::NEG_INFINITY;
        for &(sub, tok_id) in &cand_ids {
            if let Some(&v) = logits_vec.get(tok_id as usize) {
                if v > best_logit {
                    second_logit = best_logit;
                    best_logit = v;
                    best_sub = sub;
                } else if v > second_logit {
                    second_logit = v;
                }
            }
        }

        let result = if best_logit - second_logit >= 0.30 {
            Some(best_sub)
        } else {
            None
        };

        self.classified_count += 1;
        self.cache.insert(
            sig,
            result.map(|s| (category.to_string(), s.to_string())),
        );
        result
    }

    fn forward_last_logits(&mut self, prompt: &str) -> Result<Vec<f32>, String> {
        let encodings = self
            .tokenizer
            .encode(prompt, &EncodeOptions::default())
            .wait()
            .map_err(|e| format!("Tokenize failed: {e}"))?;
        let prompt_ids: Vec<u32> = encodings
            .first()
            .map(|e| e.ids().to_vec())
            .unwrap_or_default();
        if prompt_ids.is_empty() {
            return Err("Empty prompt tokens".to_string());
        }
        let input = Tensor::new(prompt_ids.as_slice(), &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("Tensor error: {e}"))?;
        let logits = self
            .weights
            .forward(&input, 0)
            .map_err(|e| format!("Inference error: {e}"))?;
        let logits = logits
            .squeeze(0)
            .map_err(|e| format!("Logits squeeze error: {e}"))?;
        let last_logits = if logits.dims().len() == 2 {
            let len = logits.dims()[0];
            logits
                .get(len - 1)
                .map_err(|e| format!("Logits index error: {e}"))?
        } else {
            logits
        };
        last_logits
            .to_vec1::<f32>()
            .map_err(|e| format!("Logits copy error: {e}"))
    }

    /// Classifies a file into a strictly validated `(Category, Subfolder)` pair.
    /// The top-level category is ALWAYS determined by file type; AI only picks
    /// ONE subfolder word from a closed whitelist so it can never invent junk folder names.
    pub fn classify_file(
        &mut self,
        file_name: &str,
        ext_lower: &str,
        snippet: Option<&str>,
    ) -> Option<(String, String)> {
        let base_category = crate::sorter::categorize_extension_bytes(ext_lower.as_bytes());

        // Instant deterministic keyword rule first (100% accurate, zero hallucinations).
        if let Some((cat, sub)) = smart_keyword_route(file_name, ext_lower, base_category) {
            self.cache_hits += 1;
            return Some((cat.to_string(), sub.to_string()));
        }

        let allowed = allowed_subfolders(base_category);
        if allowed.is_empty() {
            return Some((base_category.to_string(), "General".to_string()));
        }

        let sig = signature_key(file_name, ext_lower, snippet);
        if let Some(cached) = self.cache.get(&sig) {
            self.cache_hits += 1;
            return cached.clone();
        }

        let prompt = build_classification_prompt(
            self.spec.prompt_style,
            file_name,
            ext_lower,
            base_category,
            allowed,
            snippet,
        );
        let raw = self.generate_short(&prompt, 8).ok()?;
        let parsed = parse_allowed_subfolder(&raw, base_category, allowed);
        self.classified_count += 1;
        self.cache.insert(sig, parsed.clone());
        parsed
    }

    /// Fast flat whole-category classification:
    /// 1. Multi-signal deterministic scorer (filename tokens + content/ZIP/PDF/dimension peeks).
    /// 2. Single-forward-pass constrained logit scoring on SmolLM2 ONLY when uncertain.
    /// Zero chance of echoed filename folders like `Aakasamlookatara` or `Wallhaven-396dp9192`.
    #[allow(dead_code)]
    pub fn classify_category_only(
        &mut self,
        file_name: &str,
        ext_lower: &str,
        snippet: Option<&str>,
    ) -> String {
        let hints = crate::classifier::FileSignalHints {
            content_text: snippet.map(str::to_string),
            zip_summary: None,
            image_dims: None,
        };
        let det = crate::classifier::classify_multi_signal(file_name, ext_lower, None, 0, &hints);
        if det.confidence >= 0.72 {
            self.cache_hits += 1;
            return det.category.to_string();
        }
        if let Some((ai_cat, _conf)) = self.score_canonical_category(file_name, ext_lower, snippet) {
            return ai_cat.to_string();
        }
        det.category.to_string()
    }

    /// Smart 2-level `Category/Subfolder` classification:
    /// 1. Multi-signal deterministic scorer (high confidence -> instant, 0 hallucinations).
    /// 2. Single-forward-pass constrained logit scoring for ambiguous files only.
    /// 3. Strictly canonical categories & subfolders — zero junk folders ever.
    #[allow(dead_code)]
    pub fn classify_auto(
        &mut self,
        file_name: &str,
        ext_lower: &str,
        snippet: Option<&str>,
    ) -> (String, String) {
        let hints = crate::classifier::FileSignalHints {
            content_text: snippet.map(str::to_string),
            zip_summary: None,
            image_dims: None,
        };
        let det = crate::classifier::classify_multi_signal(file_name, ext_lower, None, 0, &hints);
        if det.confidence >= 0.72 {
            self.cache_hits += 1;
            return (det.category.to_string(), det.subfolder.to_string());
        }
        let category = self
            .score_canonical_category(file_name, ext_lower, snippet)
            .map(|(c, _)| c)
            .unwrap_or(det.category);
        let sub = if category == det.category && det.subfolder != "General" {
            det.subfolder
        } else {
            self.score_canonical_subfolder(file_name, ext_lower, category, snippet)
                .unwrap_or("General")
        };
        (category.to_string(), sub.to_string())
    }

    /// Refines a low-confidence `Classification` using single-forward-pass constrained logit scoring.
    pub fn refine_classification(
        &mut self,
        file_name: &str,
        ext_lower: &str,
        snippet: Option<&str>,
        current: &mut crate::classifier::Classification,
        pick_subfolder: bool,
    ) {
        if current.confidence >= 0.72 {
            return;
        }
        if let Some((ai_cat, prob)) = self.score_canonical_category(file_name, ext_lower, snippet) {
            if ai_cat != current.category || current.source == crate::classifier::ClassSource::Heuristic {
                current.category = ai_cat;
                current.confidence = prob.clamp(0.65, 0.90);
                current.source = crate::classifier::ClassSource::LocalAi;
                if pick_subfolder {
                    current.subfolder = self
                        .score_canonical_subfolder(file_name, ext_lower, ai_cat, snippet)
                        .unwrap_or("General");
                }
            }
        }
    }

    fn generate_short(&mut self, prompt: &str, max_tokens: usize) -> Result<String, String> {
        let encodings = self
            .tokenizer
            .encode(prompt, &EncodeOptions::default())
            .wait()
            .map_err(|e| format!("Tokenize failed: {e}"))?;
        let prompt_ids: Vec<u32> = encodings
            .first()
            .map(|e| e.ids().to_vec())
            .unwrap_or_default();
        if prompt_ids.is_empty() {
            return Err("Empty prompt tokens".to_string());
        }

        let mut next_token = {
            let input = Tensor::new(prompt_ids.as_slice(), &self.device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("Tensor error: {e}"))?;
            let logits = self
                .weights
                .forward(&input, 0)
                .map_err(|e| format!("Inference error: {e}"))?;
            let logits = logits
                .squeeze(0)
                .map_err(|e| format!("Logits squeeze error: {e}"))?;
            let last_logits = if logits.dims().len() == 2 {
                let len = logits.dims()[0];
                logits
                    .get(len - 1)
                    .map_err(|e| format!("Logits index error: {e}"))?
            } else {
                logits
            };
            argmax_token(&last_logits).map_err(|e| format!("Argmax error: {e}"))?
        };

        let mut generated = Vec::with_capacity(max_tokens);
        let mut pos = prompt_ids.len();

        for _ in 0..max_tokens {
            if self.eos_token_ids.contains(&next_token) {
                break;
            }
            generated.push(next_token);

            // Early stop when a newline is decoded.
            if let Ok(text) = self.tokenizer.decode(&generated, &DecodeOptions::default()) {
                if text.contains('\n') || text.contains('\r') {
                    return Ok(text);
                }
            }

            let input = Tensor::new(&[next_token], &self.device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("Tensor step error: {e}"))?;
            let logits = self
                .weights
                .forward(&input, pos)
                .map_err(|e| format!("Inference step error: {e}"))?;
            let logits = logits
                .squeeze(0)
                .map_err(|e| format!("Logits squeeze error: {e}"))?;
            let last_logits = if logits.dims().len() == 2 {
                let len = logits.dims()[0];
                logits
                    .get(len - 1)
                    .map_err(|e| format!("Logits index error: {e}"))?
            } else {
                logits
            };
            next_token = argmax_token(&last_logits).map_err(|e| format!("Argmax error: {e}"))?;
            pos += 1;
        }

        self.tokenizer
            .decode(&generated, &DecodeOptions::default())
            .map_err(|e| format!("Decode failed: {e}"))
    }
}

fn argmax_token(logits: &Tensor) -> candle_core::Result<u32> {
    // Native Candle argmax avoids copying the full ~196 KB vocab logits Vec<f32> on every token.
    logits.argmax(0)?.to_scalar::<u32>()
}

/// Closed whitelist of clean subfolder names per category so small LLMs can never hallucinate junk folders.
pub fn allowed_subfolders(category: &str) -> &'static [&'static str] {
    match category {
        "Documents" => &[
            "IDs",
            "Certificates",
            "Invoices",
            "Receipts",
            "Academic",
            "Resumes",
            "Notes",
            "Reports",
            "Slides",
            "Spreadsheets",
            "Books",
            "Legal",
            "Work",
            "Personal",
            "General",
        ],
        "Images" => &[
            "Wallpapers",
            "Screenshots",
            "Photos",
            "Graphics",
            "Icons",
            "General",
        ],
        "Code" => &[
            "Python",
            "JavaScript",
            "Rust",
            "Web",
            "Config",
            "Data",
            "General",
        ],
        "Archives" => &["Installers", "Backups", "Mods", "General"],
        _ => &[],
    }
}

/// Instant deterministic keyword router for obvious real-world file names (zero hallucination risk).
pub fn smart_keyword_route(
    file_name: &str,
    ext_lower: &str,
    base_category: &str,
) -> Option<(&'static str, &'static str)> {
    let lower = file_name.to_ascii_lowercase();

    match base_category {
        "Documents" => {
            if contains_any(&lower, &["aadhaar", "aadhar", "adhar", "apaar", "passport", "voter", "pan card", "driving", "license"]) {
                return Some(("Documents", "IDs"));
            }
            if contains_any(&lower, &["marksheet", "admit", "character", "migration", "transfer", "certificate", "diploma", "transcript", "degree"]) {
                return Some(("Documents", "Certificates"));
            }
            if contains_any(&lower, &["invoice", "inv-", "bill"]) {
                return Some(("Documents", "Invoices"));
            }
            if contains_any(&lower, &["receipt", "payment", "acknowledgement", "order"]) {
                return Some(("Documents", "Receipts"));
            }
            if contains_any(&lower, &["resume", "cv"]) {
                return Some(("Documents", "Resumes"));
            }
            if contains_any(&lower, &["assignment", "lab", "syllabus", "lecture", "exam", "homework", "study", "notes"]) {
                return Some(("Documents", "Academic"));
            }
            if matches!(ext_lower, "ppt" | "pptx" | "odp" | "key") {
                return Some(("Documents", "Slides"));
            }
            if matches!(ext_lower, "xls" | "xlsx" | "ods" | "csv" | "numbers") {
                return Some(("Documents", "Spreadsheets"));
            }
            if matches!(ext_lower, "epub" | "mobi") {
                return Some(("Documents", "Books"));
            }
        }
        "Images" => {
            if contains_any(&lower, &["wallhaven", "wallpaper", "1920x1080", "2560x1440", "3840x2160", "4k"]) {
                return Some(("Images", "Wallpapers"));
            }
            if contains_any(&lower, &["screenshot", "screen shot", "snip"]) {
                return Some(("Images", "Screenshots"));
            }
            if contains_any(&lower, &["img_", "dsc_", "pxl_", "dcim", "photo"]) {
                return Some(("Images", "Photos"));
            }
            if ext_lower == "ico" {
                return Some(("Images", "Icons"));
            }
            if matches!(ext_lower, "svg" | "psd" | "ai" | "eps") {
                return Some(("Images", "Graphics"));
            }
        }
        "Code" => {
            if matches!(ext_lower, "py" | "ipynb") {
                return Some(("Code", "Python"));
            }
            if matches!(ext_lower, "js" | "ts" | "jsx" | "tsx") {
                return Some(("Code", "JavaScript"));
            }
            if ext_lower == "rs" {
                return Some(("Code", "Rust"));
            }
            if matches!(ext_lower, "html" | "htm" | "css" | "scss") {
                return Some(("Code", "Web"));
            }
            if matches!(ext_lower, "json" | "yaml" | "yml" | "toml" | "ini" | "cfg" | "conf" | "env" | "xml") {
                return Some(("Code", "Config"));
            }
            if matches!(ext_lower, "sql") {
                return Some(("Code", "Data"));
            }
        }
        "Archives" => {
            if contains_any(&lower, &["backup", "photos-", "archive"]) {
                return Some(("Archives", "Backups"));
            }
            if contains_any(&lower, &["mod", "preset", "patch", "recomp", "installer"]) {
                return Some(("Archives", "Mods"));
            }
        }
        _ => {}
    }

    None
}

#[inline]
fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn build_classification_prompt(
    _style: PromptStyle,
    file_name: &str,
    ext_lower: &str,
    base_category: &str,
    allowed: &[&str],
    snippet: Option<&str>,
) -> String {
    let options = allowed.join(", ");
    let mut user = format!("Category: {base_category}\nFile: {file_name}\nExt: {ext_lower}");
    if let Some(s) = snippet {
        let trimmed: String = s.chars().take(120).collect();
        if !trimmed.trim().is_empty() {
            user.push_str(&format!("\nSnippet: {}", trimmed.replace('\n', " ")));
        }
    }
    format!(
        "<|im_start|>system\n\
         Pick ONE exact word from this list: {options}. Reply with that single word only.\n\
         <|im_end|>\n\
         <|im_start|>user\n\
         {user}\n\
         <|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

fn build_calibrated_logit_prompt(
    options: &str,
    file_name: &str,
    ext_lower: &str,
    snippet: Option<&str>,
) -> String {
    let mut user = format!("File: {file_name}");
    if !ext_lower.is_empty() {
        user.push_str(&format!(" (.{ext_lower})"));
    }
    if let Some(s) = snippet {
        let clean: String = s
            .chars()
            .filter(|c| !c.is_control() || *c == ' ')
            .take(100)
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !clean.is_empty() {
            user.push_str(&format!("\nHint: {clean}"));
        }
    }
    format!(
        "<|im_start|>system\n\
         Classify into ONE exact category: {options}.\n\
         invoice.pdf -> Finance\n\
         resume.docx -> Career\n\
         blood_test.pdf -> Health\n\
         flight_ticket.pdf -> Travel\n\
         marksheet.pdf -> Education\n\
         <|im_end|>\n\
         <|im_start|>user\n\
         {user}\n\
         <|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

fn build_subfolder_logit_prompt(
    file_name: &str,
    ext_lower: &str,
    category: &str,
    allowed: &[&str],
    snippet: Option<&str>,
) -> String {
    let options = allowed.join(", ");
    let mut user = format!("Category: {category}\nFile: {file_name} (.{ext_lower})");
    if let Some(s) = snippet {
        let clean: String = s
            .chars()
            .filter(|c| !c.is_control() || *c == ' ')
            .take(100)
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !clean.is_empty() {
            user.push_str(&format!("\nHint: {clean}"));
        }
    }
    format!(
        "<|im_start|>system\n\
         Pick ONE exact subfolder from: {options}. Reply with that word only.\n\
         <|im_end|>\n\
         <|im_start|>user\n\
         {user}\n\
         <|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

#[cfg(test)]
/// Validates single-word flat AI Category output, reusing strict noise/extension/OS-path guards.
pub fn validate_ai_category_only(raw: &str, ext_lower: &str) -> Option<String> {
    let first_line = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    if first_line.contains("..") {
        return None;
    }
    let rhs = first_line
        .rsplit("->")
        .next()
        .unwrap_or(first_line)
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ' ' | '-' | ':'));

    let first_seg = rhs
        .replace('\\', "/")
        .split('/')
        .map(str::trim)
        .find(|s| !s.is_empty())?
        .to_string();

    let cat = clean_ai_segment(&first_seg, ext_lower)?;
    if cat.eq_ignore_ascii_case("category") || cat.eq_ignore_ascii_case("subfolder") {
        return None;
    }
    Some(cat)
}

#[cfg(test)]
/// Strict semantic validator for AI Auto Sort output.
/// Allows any clean AI-chosen `Category/Subfolder` while blocking echoed filenames,
/// jammed extensions (`aadhaarpdf`, `1png`), code fragments (`import numpy`), dates, and OS paths.
pub fn validate_ai_auto_pair(raw: &str, ext_lower: &str) -> Option<(String, String)> {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    if first_line.contains("..") {
        return None;
    }

    // Strip arrow prefixes if small model echoes "foo -> Finance/Invoices"
    let rhs = first_line
        .rsplit("->")
        .next()
        .unwrap_or(first_line)
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ' ' | '-' | ':'));

    let normalized = rhs.replace('\\', "/");
    let mut raw_parts = normalized.split('/').map(str::trim).filter(|s| !s.is_empty());
    let cat_raw = raw_parts.next()?;
    let sub_raw = raw_parts.next().unwrap_or("General");

    // Reject if model produced too many path levels (e.g. a full filesystem path)
    if raw_parts.next().is_some() {
        return None;
    }

    let category = clean_ai_segment(cat_raw, ext_lower)?;
    let subfolder = clean_ai_segment(sub_raw, ext_lower).unwrap_or_else(|| "General".to_string());

    if category.eq_ignore_ascii_case("none")
        || category.eq_ignore_ascii_case("unknown")
        || category.eq_ignore_ascii_case("category")
        || subfolder.eq_ignore_ascii_case("subfolder")
    {
        return None;
    }

    Some((category, subfolder))
}

#[cfg(test)]
fn clean_ai_segment(raw: &str, ext_lower: &str) -> Option<String> {
    const BLOCKED_EXACT: &[&str] = &[
        "windows",
        "system32",
        "appdata",
        "program files",
        "programdata",
        "users",
        "desktop",
        "file",
        "files",
        "preview",
        "snippet",
        "content",
        "ext",
        "extension",
        "reply",
        "output",
        "answer",
        "example",
        "examples",
        "unknown",
        "none",
        "misc",
    ];
    const BLOCKED_PREFIXES: &[&str] = &[
        "import ",
        "from ",
        "def ",
        "class ",
        "function ",
        "const ",
        "let ",
        "var ",
        "file ",
        "preview ",
        "content ",
        "received ",
        "ext ",
        "category ",
    ];
    const JAMMED_EXTS: &[&str] = &[
        "pdf", "png", "jpg", "jpeg", "gif", "webp", "txt", "md", "doc", "docx", "xls", "xlsx",
        "ppt", "pptx", "csv", "zip", "rar", "7z", "mp4", "mp3", "wav", "mkv", "exe", "msi",
        "py", "js", "ts", "rs", "json", "html", "css",
    ];

    let mut cleaned = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == ' ' || c == '-' || c == '&' {
            cleaned.push(c);
        }
    }
    let trimmed = cleaned.trim().trim_matches(|c: char| c == '-' || c == ' ');
    let words: Vec<&str> = trimmed.split_whitespace().take(2).collect();
    if words.is_empty() {
        return None;
    }
    let joined = words.join(" ");
    let lower = joined.to_ascii_lowercase();

    if joined.len() < 3 || joined.len() > 24 {
        return None;
    }
    // Must contain at least 3 ASCII letters (blocks "1", "2023-01-01", "12345", "1png")
    let alpha_count = lower.bytes().filter(|b| b.is_ascii_alphabetic()).count();
    if alpha_count < 3 {
        return None;
    }
    // Reject tokens dominated by digits/dashes (dates, IDs, invoice codes)
    let digit_count = lower.bytes().filter(|b| b.is_ascii_digit()).count();
    if digit_count * 2 >= lower.len() {
        return None;
    }
    if BLOCKED_EXACT.contains(&lower.as_str()) {
        return None;
    }
    if BLOCKED_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return None;
    }
    // Reject jammed file extensions like "Aadhaarpdf", "File READMEmd", "1401exe"
    if !ext_lower.is_empty() && lower.len() > ext_lower.len() && lower.ends_with(ext_lower) {
        return None;
    }
    for &ext in JAMMED_EXTS {
        if lower.len() > ext.len() + 2 && lower.ends_with(ext) {
            let prev = lower.as_bytes()[lower.len() - ext.len() - 1];
            if prev.is_ascii_alphanumeric() {
                return None;
            }
        }
    }

    let title = words
        .into_iter()
        .map(|w| {
            let mut ch = w.chars();
            match ch.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + &ch.as_str().to_ascii_lowercase(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    Some(title)
}

/// Strictly validates that the AI output matches one of the allowed closed subfolders.
/// Anything else is rejected cleanly so the model can NEVER invent random folder names.
pub fn parse_allowed_subfolder(
    raw: &str,
    base_category: &str,
    allowed: &[&str],
) -> Option<(String, String)> {
    let first_line = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    let cleaned = first_line
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != ' ')
        .to_ascii_lowercase();

    for &opt in allowed {
        let opt_lower = opt.to_ascii_lowercase();
        if cleaned == opt_lower
            || cleaned.split_whitespace().next() == Some(opt_lower.as_str())
        {
            return Some((base_category.to_string(), opt.to_string()));
        }
    }
    None
}

/// Normalizes a filename into a compact semantic signature so similar files reuse AI output.
fn signature_key(file_name: &str, ext_lower: &str, snippet: Option<&str>) -> String {
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let mut key = String::with_capacity(stem.len() + ext_lower.len() + 8);
    let mut last_sep = false;
    for b in stem.bytes() {
        if b.is_ascii_alphabetic() {
            key.push((b | 0x20) as char);
            last_sep = false;
        } else if !last_sep && !key.is_empty() {
            key.push('_');
            last_sep = true;
        }
    }
    key.push('.');
    key.push_str(ext_lower);
    if snippet.is_some() {
        // Include tiny hash of snippet so distinct content inside generic filenames (doc1.txt) stays accurate.
        let mut h: u64 = 0xcbf29ce484222325;
        for b in snippet.unwrap().bytes().take(160) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        key.push('#');
        key.push_str(&format!("{h:x}"));
    }
    key
}

/// Heuristic identifying ambiguous/generic files where AI classification adds real value.
pub fn is_ambiguous_file(file_name: &str, ext_lower: &str) -> bool {
    if matches!(
        ext_lower,
        "pdf" | "doc" | "docx" | "txt" | "rtf" | "md" | "csv" | "xlsx" | "xls" | "ppt" | "pptx"
            | "odt" | "bin" | "dat" | ""
    ) {
        return true;
    }
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name)
        .to_ascii_lowercase();
    stem.starts_with("img_")
        || stem.starts_with("dsc_")
        || stem.starts_with("pxl_")
        || stem.starts_with("scan")
        || stem.starts_with("doc")
        || stem.starts_with("screenshot")
        || stem.starts_with("untitled")
        || stem.starts_with("download")
        || stem.starts_with("file")
        || stem.chars().all(|c| c.is_ascii_digit() || c == '-' || c == '_')
}

/// Safely reads up to 256 UTF-8 bytes from small plain-text files for AI context.
pub fn read_text_snippet(path: &Path, ext_lower: &str) -> Option<String> {
    if !matches!(ext_lower, "txt" | "md" | "csv" | "log" | "json" | "toml" | "yaml" | "yml") {
        return None;
    }
    let mut f = File::open(path).ok()?;
    let mut buf = [0u8; 256];
    let n = f.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    let text = String::from_utf8_lossy(&buf[..n]);
    let cleaned = text.trim();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

/// Also checks filename-echo guard when validating legacy free-form suggestions.
#[cfg(test)]
#[allow(dead_code)]
pub fn validate_ai_label_no_echo(candidate: &str, file_name: &str, ext_lower: &str) -> Option<String> {
    let clean = clean_ai_segment(candidate, ext_lower)?;
    if crate::classifier::is_filename_echo(&clean, file_name) {
        return None;
    }
    Some(clean)
}

/// Returns true if a text snippet is likely helpful because the filename stem is generic.
#[allow(dead_code)]
pub fn should_read_snippet(file_name: &str, ext_lower: &str) -> bool {
    if !matches!(ext_lower, "txt" | "md" | "csv" | "log" | "json" | "toml" | "yaml" | "yml") {
        return false;
    }
    is_ambiguous_file(file_name, ext_lower)
}

#[cfg(test)]
/// Legacy free-form parser retained only for traversal-guard unit tests.
pub fn parse_ai_folder_pair(raw: &str) -> Option<(String, String)> {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    if first_line.contains("..") {
        return None;
    }
    let cleaned = first_line
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ' '));

    let normalized = cleaned.replace('\\', "/");
    let mut parts = normalized
        .split('/')
        .map(sanitize_folder_label)
        .filter(|s| !s.is_empty());

    let category = parts.next()?;
    let subfolder = parts.next().unwrap_or_else(|| "General".to_string());

    if category.len() > 28 || subfolder.len() > 28 {
        return None;
    }
    if matches!(
        category.to_ascii_lowercase().as_str(),
        "none" | "unknown" | "windows" | "system32" | "appdata" | "program files"
    ) {
        return None;
    }

    Some((title_case(&category), title_case(&subfolder)))
}

#[cfg(test)]
fn sanitize_folder_label(input: &str) -> String {
    let mut out = String::new();
    for c in input.chars() {
        if c.is_ascii_alphanumeric() || c == ' ' || c == '-' || c == '&' {
            out.push(c);
        }
    }
    let trimmed = out.trim().trim_matches('.');
    if trimmed == ".." || trimmed.is_empty() {
        String::new()
    } else {
        trimmed.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
    }
}

#[cfg(test)]
fn title_case(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_only_smollm2_360m() {
        assert_eq!(MODELS.len(), 1);
        assert_eq!(MODELS[0].id, "smollm2-360m");
        assert!(MODELS[0].gguf_url.starts_with("https://huggingface.co/"));
        assert!(MODELS[0].tokenizer_url.starts_with("https://huggingface.co/"));
        assert!(MODELS[0].approx_bytes > 100_000_000);
    }

    #[test]
    fn sanitizes_ai_output_and_blocks_traversal() {
        assert_eq!(
            parse_ai_folder_pair("Finance/Invoices\nextra stuff"),
            Some(("Finance".to_string(), "Invoices".to_string()))
        );
        assert_eq!(
            parse_ai_folder_pair("`documents\\tax returns`"),
            Some(("Documents".to_string(), "Tax Returns".to_string()))
        );
        assert_eq!(parse_ai_folder_pair("../../Windows/System32"), None);
        assert_eq!(parse_ai_folder_pair("Windows/System32"), None);
        assert_eq!(parse_ai_folder_pair("..."), None);
        assert_eq!(parse_ai_folder_pair("unknown/foo"), None);
        assert_eq!(parse_ai_folder_pair("   \n  "), None);
    }

    #[test]
    fn enforces_closed_subfolder_whitelist_and_keywords() {
        let docs_allowed = allowed_subfolders("Documents");
        assert_eq!(
            parse_allowed_subfolder("Invoices\n", "Documents", docs_allowed),
            Some(("Documents".to_string(), "Invoices".to_string()))
        );
        assert_eq!(
            parse_allowed_subfolder("10th Marksheetpdf", "Documents", docs_allowed),
            None
        );
        assert_eq!(
            parse_allowed_subfolder("Import Numpy", "Documents", docs_allowed),
            None
        );
        assert_eq!(
            parse_allowed_subfolder("1png", "Images", allowed_subfolders("Images")),
            None
        );
        assert_eq!(
            smart_keyword_route("Aadhaar.pdf", "pdf", "Documents"),
            Some(("Documents", "IDs"))
        );
        assert_eq!(
            smart_keyword_route("10th_Marksheet.pdf", "pdf", "Documents"),
            Some(("Documents", "Certificates"))
        );
        assert_eq!(
            smart_keyword_route("wallhaven-6l7zv6_1920x1080.png", "png", "Images"),
            Some(("Images", "Wallpapers"))
        );
    }

    #[test]
    fn validates_ai_auto_sort_and_rejects_noisy_outputs() {
        assert_eq!(
            validate_ai_auto_pair("Finance/Invoices\n", "pdf"),
            Some(("Finance".to_string(), "Invoices".to_string()))
        );
        assert_eq!(
            validate_ai_auto_pair("education/certificates", "pdf"),
            Some(("Education".to_string(), "Certificates".to_string()))
        );
        assert_eq!(
            validate_ai_auto_pair("goa.jpg -> Photos/Travel", "jpg"),
            Some(("Photos".to_string(), "Travel".to_string()))
        );
        assert_eq!(validate_ai_auto_pair("1png", "png"), None);
        assert_eq!(validate_ai_auto_pair("Aadhaarpdf", "pdf"), None);
        assert_eq!(validate_ai_auto_pair("File READMEmd", "md"), None);
        assert_eq!(validate_ai_auto_pair("Import Numpy", "py"), None);
        assert_eq!(validate_ai_auto_pair("Received 2023-01-01", "pdf"), None);
        assert_eq!(validate_ai_auto_pair("../../Windows/System32", "exe"), None);
        assert_eq!(validate_ai_auto_pair("123456/789", "txt"), None);
        assert_eq!(validate_ai_auto_pair("Category/Subfolder", "pdf"), None);
    }

    #[test]
    fn validates_ai_category_only_and_rejects_noise() {
        assert_eq!(
            validate_ai_category_only("Finance\n", "pdf"),
            Some("Finance".to_string())
        );
        assert_eq!(
            validate_ai_category_only("education/certificates", "pdf"),
            Some("Education".to_string())
        );
        assert_eq!(
            validate_ai_category_only("goa.jpg -> Photos", "jpg"),
            Some("Photos".to_string())
        );
        assert_eq!(validate_ai_category_only("1png", "png"), None);
        assert_eq!(validate_ai_category_only("Aadhaarpdf", "pdf"), None);
        assert_eq!(validate_ai_category_only("Import Numpy", "py"), None);
        assert_eq!(validate_ai_category_only("2026-01-01", "txt"), None);
        assert_eq!(validate_ai_category_only("Windows", "exe"), None);
        assert_eq!(validate_ai_category_only("../../etc", "txt"), None);
        assert_eq!(validate_ai_category_only("a", "txt"), None);
    }

    #[test]
    fn detects_ambiguous_files_and_normalizes_signatures() {
        assert!(is_ambiguous_file("invoice_2026_01.pdf", "pdf"));
        assert!(is_ambiguous_file("IMG_4821.jpg", "jpg"));
        assert!(!is_ambiguous_file("sunset_beach.jpg", "jpg"));
        assert_eq!(
            signature_key("invoice_2026_01.pdf", "pdf", None),
            signature_key("invoice_2025_99.pdf", "pdf", None)
        );
    }

    #[test]
    #[ignore]
    fn live_https_download_probe_native_tls() {
        let tls_config = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::NativeTls)
            .build();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .tls_config(tls_config)
            .build()
            .into();
        for spec in MODELS {
            let resp = agent.head(spec.gguf_url).call().unwrap();
            assert_eq!(resp.status().as_u16(), 200);
            let resp_tok = agent.head(spec.tokenizer_url).call().unwrap();
            assert_eq!(resp_tok.status().as_u16(), 200);
        }
    }
}
