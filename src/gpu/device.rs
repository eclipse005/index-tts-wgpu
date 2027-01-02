use anyhow::{bail, Context, Result};

/// Adapter that actually opened, for reporting and assertions.
#[derive(Clone, Debug)]
pub struct AdapterReport {
    pub index: usize,
    pub name: String,
    pub backend: &'static str,
    pub device_type: &'static str,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
    pub shader_f16: bool,
    pub subgroups: bool,
    pub binding_arrays: bool,
    pub max_buffer_size: u64,
    pub max_storage_binding_size: u64,
}

impl AdapterReport {
    pub fn summary(&self) -> String {
        format!(
            "#{} {} ({}, {}) vendor 0x{:04x} device 0x{:04x} driver {} / {} [f16={} subgroups={} bind_arr={} max_buf={:.2}GB]",
            self.index,
            self.name,
            self.backend,
            self.device_type,
            self.vendor,
            self.device,
            self.driver,
            self.driver_info,
            self.shader_f16,
            self.subgroups,
            self.binding_arrays,
            self.max_buffer_size as f64 / (1024.0 * 1024.0 * 1024.0),
        )
    }
}

pub fn enabled_backends() -> wgpu::Backends {
    wgpu::Backends::from_env().unwrap_or(
        wgpu::Backends::PRIMARY | wgpu::Backends::GL | wgpu::Backends::BROWSER_WEBGPU,
    )
}

fn device_type_label(kind: wgpu::DeviceType) -> &'static str {
    match kind {
        wgpu::DeviceType::DiscreteGpu => "discrete",
        wgpu::DeviceType::IntegratedGpu => "integrated",
        wgpu::DeviceType::VirtualGpu => "virtual",
        wgpu::DeviceType::Cpu => "cpu",
        wgpu::DeviceType::Other => "other",
    }
}

fn backend_label(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Dx12 => "dx12",
        wgpu::Backend::Gl => "gl",
        wgpu::Backend::BrowserWebGpu => "webgpu",
        _ => "other",
    }
}

fn parse_backend_name(name: &str) -> Option<wgpu::Backend> {
    match name {
        "vulkan" | "vk" => Some(wgpu::Backend::Vulkan),
        "metal" | "mtl" => Some(wgpu::Backend::Metal),
        "dx12" | "d3d12" => Some(wgpu::Backend::Dx12),
        "gl" | "gles" | "opengl" => Some(wgpu::Backend::Gl),
        "webgpu" => Some(wgpu::Backend::BrowserWebGpu),
        _ => None,
    }
}

fn adapter_listing(adapters: &[wgpu::Adapter]) -> String {
    let mut out = String::new();
    for (i, a) in adapters.iter().enumerate() {
        let info = a.get_info();
        out.push_str(&format!(
            "\n  #{} {} ({}, {})",
            i,
            info.name,
            backend_label(info.backend),
            device_type_label(info.device_type)
        ));
    }
    out
}

pub fn enumerate_adapters() -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let backends = enabled_backends();
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

fn is_primary_backend(b: wgpu::Backend) -> bool {
    matches!(
        b,
        wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12
    )
}

pub fn is_cpu_spec(spec: Option<&str>) -> bool {
    spec.unwrap_or("").trim().eq_ignore_ascii_case("cpu")
}

pub fn is_auto_spec(spec: Option<&str>) -> bool {
    matches!(
        spec.unwrap_or("").trim().to_ascii_lowercase().as_str(),
        "" | "auto" | "default"
    )
}

fn force_no_gpu() -> bool {
    std::env::var_os("INDEX_TTS_FORCE_NO_GPU").is_some_and(|v| v != "0" && !v.is_empty())
}

fn select_auto(adapters: &[wgpu::Adapter]) -> Option<usize> {
    if force_no_gpu() {
        return None;
    }
    let prefs: &[fn(&wgpu::AdapterInfo) -> bool] = &[
        |i| is_primary_backend(i.backend) && i.device_type == wgpu::DeviceType::DiscreteGpu,
        |i| is_primary_backend(i.backend) && i.device_type == wgpu::DeviceType::IntegratedGpu,
        |i| is_primary_backend(i.backend) && i.device_type == wgpu::DeviceType::VirtualGpu,
        |i| i.backend == wgpu::Backend::BrowserWebGpu && i.device_type != wgpu::DeviceType::Cpu,
        |i| i.device_type == wgpu::DeviceType::DiscreteGpu,
        |i| i.device_type == wgpu::DeviceType::IntegratedGpu,
        |i| i.device_type != wgpu::DeviceType::Cpu,
    ];
    for pred in prefs {
        if let Some(idx) = adapters.iter().position(|a| pred(&a.get_info())) {
            return Some(idx);
        }
    }
    None
}

#[derive(Clone)]
pub struct DeviceState {
    pub _instance: wgpu::Instance,
    pub _adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub report: AdapterReport,
    /// Whether the adapter supports optional storage-buffer binding arrays.
    pub binding_arrays: bool,
    /// Whether the adapter supports native WGSL f16 compute.
    pub shader_f16: bool,
}

/// Open a wgpu compute adapter across all enabled backends (Metal/Vulkan/GL/WebGPU,
/// plus `WGPU_BACKEND` override). Default selection prefers discrete -> integrated
/// -> virtual GPUs on primary backends (never silently falling back to software CPU).
///
/// Explicit `spec` forms:
/// - `auto` / `default` / empty
/// - `discrete`, `integrated`, `cpu` / `wgpu-cpu` / `software`
/// - `<backend>` or `<backend>:<index>` (`vulkan`, `metal`, `dx12`, `gl`, `webgpu`)
/// - `#<index>` or bare `<index>` (global enumeration index)
/// - case-insensitive adapter-name substring
pub fn open_device(spec: Option<&str>) -> Result<DeviceState> {
    let text = spec.unwrap_or("").trim();
    let lower = text.to_ascii_lowercase();
    if is_auto_spec(spec) && force_no_gpu() {
        bail!("no hardware GPU adapter available (INDEX_TTS_FORCE_NO_GPU=1)");
    }
    let (instance, adapters) = enumerate_adapters();
    if adapters.is_empty() {
        bail!("no wgpu adapter available");
    }
    let listing = adapter_listing(&adapters);
    let index = match lower.as_str() {
        "" | "auto" | "default" => select_auto(&adapters).with_context(|| {
            format!(
                "no hardware GPU adapter available; adapters:{listing}\n\
                 pass an explicit device (e.g. #0, vulkan:0, metal:0, cpu or a name substring)"
            )
        })?,
        "discrete" => adapters
            .iter()
            .position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .with_context(|| format!("no discrete GPU available; adapters:{listing}"))?,
        "integrated" => adapters
            .iter()
            .position(|a| a.get_info().device_type == wgpu::DeviceType::IntegratedGpu)
            .with_context(|| format!("no integrated GPU available; adapters:{listing}"))?,
        "cpu" | "wgpu-cpu" | "wgpu:cpu" | "software" => adapters
            .iter()
            .position(|a| a.get_info().device_type == wgpu::DeviceType::Cpu)
            .with_context(|| format!("no software CPU adapter available; adapters:{listing}"))?,
        _ if lower.starts_with('#') => {
            let n: usize = lower[1..]
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid adapter index in {text:?}"))?;
            if n >= adapters.len() {
                bail!("requested adapter #{n} is unavailable; adapters:{listing}");
            }
            n
        }
        _ if lower.chars().all(|c| c.is_ascii_digit()) => {
            let n: usize = lower
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid adapter index in {text:?}"))?;
            if n >= adapters.len() {
                bail!("requested adapter #{n} is unavailable; adapters:{listing}");
            }
            n
        }
        _ => {
            if let Some(target_backend) = parse_backend_name(&lower) {
                adapters
                    .iter()
                    .position(|a| {
                        a.get_info().backend == target_backend
                            && a.get_info().device_type != wgpu::DeviceType::Cpu
                    })
                    .or_else(|| {
                        adapters
                            .iter()
                            .position(|a| a.get_info().backend == target_backend)
                    })
                    .with_context(|| format!("no {lower} adapter available; adapters:{listing}"))?
            } else if let Some((bname, idx_str)) = lower.split_once(':') {
                if let Some(target_backend) = parse_backend_name(bname) {
                    let n: usize = idx_str
                        .parse()
                        .map_err(|_| anyhow::anyhow!("invalid adapter index in {text:?}"))?;
                    adapters
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| a.get_info().backend == target_backend)
                        .nth(n)
                        .map(|(i, _)| i)
                        .with_context(|| {
                            format!("requested adapter {text:?} is unavailable; adapters:{listing}")
                        })?
                } else {
                    adapters
                        .iter()
                        .position(|a| a.get_info().name.to_ascii_lowercase().contains(&lower))
                        .with_context(|| {
                            format!("no adapter name contains {text:?}; adapters:{listing}")
                        })?
                }
            } else {
                adapters
                    .iter()
                    .position(|a| a.get_info().name.to_ascii_lowercase().contains(&lower))
                    .with_context(|| {
                        format!("no adapter name contains {text:?}; adapters:{listing}")
                    })?
            }
        }
    };

    let adapter = adapters[index].clone();
    let info = adapter.get_info();
    let features = adapter.features();
    let limits = adapter.limits();
    let array_features = wgpu::Features::BUFFER_BINDING_ARRAY
        | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
    let binding_arrays = features.contains(array_features);
    let shader_f16 = features.contains(wgpu::Features::SHADER_F16);
    let subgroups = features.contains(wgpu::Features::SUBGROUP);

    let report = AdapterReport {
        index,
        name: info.name.clone(),
        backend: backend_label(info.backend),
        device_type: device_type_label(info.device_type),
        vendor: info.vendor,
        device: info.device,
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
        shader_f16,
        subgroups,
        binding_arrays,
        max_buffer_size: limits.max_buffer_size,
        max_storage_binding_size: limits.max_storage_buffer_binding_size,
    };
    let mut required_features = wgpu::Features::empty();
    if binding_arrays {
        required_features |= array_features;
    }
    if shader_f16 {
        required_features |= wgpu::Features::SHADER_F16;
    }
    if subgroups {
        required_features |= wgpu::Features::SUBGROUP;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("index-tts-wgpu"),
        required_features,
        required_limits: limits,
        ..Default::default()
    }))
    .context("request wgpu device")?;
    Ok(DeviceState {
        _instance: instance,
        _adapter: adapter,
        device,
        queue,
        report,
        binding_arrays,
        shader_f16,
    })
}
