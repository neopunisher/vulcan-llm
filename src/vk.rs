//! Thin, opinionated Vulkan layer for exactly one device class: AMD GCN (RADV),
//! wave64, compute-only. No allocator abstraction, no generic backends.
//!
//! * push descriptors (VK_KHR_push_descriptor) -> GCN scalar buffer descriptors,
//!   no descriptor pools, cheap re-recording for prefill.
//! * one dedicated allocation per buffer (we have < 400 buffers).
//! * explicit compute->compute barriers, so independent matmuls (q/k/v,
//!   gate/up) can run side by side.

use anyhow::{bail, Context, Result};
use ash::vk;

pub struct Gpu {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pushd: ash::khr::push_descriptor::Device,
    pub pool: vk::CommandPool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    pub ts_period_ns: f32,
    pub cu_count: u32,
    /// Everything created through this Gpu, destroyed with it, so a server can
    /// drop one model and load another without leaking VRAM.
    owned: std::sync::Mutex<Vec<Owned>>,
}

enum Owned {
    Buffer(vk::Buffer, vk::DeviceMemory),
    Kernel(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout),
    Fence(vk::Fence),
    QueryPool(vk::QueryPool),
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            let owned = std::mem::take(self.owned.get_mut().unwrap_or_else(|p| p.into_inner()));
            for o in owned.into_iter().rev() {
                match o {
                    Owned::Buffer(b, m) => {
                        self.device.destroy_buffer(b, None);
                        self.device.free_memory(m, None);
                    }
                    Owned::Kernel(p, l, s) => {
                        self.device.destroy_pipeline(p, None);
                        self.device.destroy_pipeline_layout(l, None);
                        self.device.destroy_descriptor_set_layout(s, None);
                    }
                    Owned::Fence(f) => self.device.destroy_fence(f, None),
                    Owned::QueryPool(q) => self.device.destroy_query_pool(q, None),
                }
            }
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[derive(Clone, Copy)]
pub struct Buffer {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
    pub ptr: *mut u8, // non-null when host mapped
}
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn all(&self) -> BufRange {
        BufRange { buf: self.buf, off: 0, len: self.size }
    }
    pub fn at(&self, off: u64) -> BufRange {
        BufRange { buf: self.buf, off, len: self.size - off }
    }
}

#[derive(Clone, Copy)]
pub struct BufRange {
    pub buf: vk::Buffer,
    pub off: u64,
    pub len: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mem {
    /// VRAM, not host visible.
    Device,
    /// The host-visible window of VRAM (256 MiB on a card without resizable
    /// BAR): as fast for the GPU as `Device`, a separate heap.
    DeviceVisible,
    /// System RAM (staging, and the GPU-visible overflow when VRAM is full).
    Host,
    /// Cached system RAM for reading results back.
    Readback,
}

pub struct Kernel {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub n_bind: u32,
    pub name: &'static str,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load().context("loading libvulkan")?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"vulcan")
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            let pdevs = instance.enumerate_physical_devices()?;
            let mut pick = None;
            for &p in &pdevs {
                let props = instance.get_physical_device_properties(p);
                let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
                if props.vendor_id == 0x1002 && props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    pick = Some((p, props, name));
                    break;
                }
            }
            let Some((pdev, props, name)) = pick else {
                bail!("no AMD discrete GPU found (set VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json)");
            };

            // Subgroup must be 64 — every reduction in the shaders assumes one wave == one workgroup of 64.
            let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
            let mut core = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut core);
            instance.get_physical_device_properties2(pdev, &mut p2);
            if sg.subgroup_size != 64 {
                bail!("expected wave64 GCN, got subgroup size {}", sg.subgroup_size);
            }
            let cu_count = core.shader_engine_count * core.shader_arrays_per_engine_count * core.compute_units_per_shader_array;

            let qfam = instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("no compute queue")? as u32;
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
            let exts = [ash::khr::push_descriptor::NAME.as_ptr(), ash::ext::memory_budget::NAME.as_ptr()];
            let device = instance.create_device(
                pdev,
                &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts),
                None,
            )?;
            let queue = device.get_device_queue(qfam, 0);
            let pushd = ash::khr::push_descriptor::Device::new(&instance, &device);
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            Ok(Self {
                _entry: entry,
                instance,
                pdev,
                device,
                queue,
                pushd,
                pool,
                mem_props,
                name,
                ts_period_ns: props.limits.timestamp_period,
                cu_count,
                owned: std::sync::Mutex::new(Vec::new()),
            })
        }
    }

    fn own(&self, o: Owned) {
        self.owned.lock().unwrap_or_else(|p| p.into_inner()).push(o);
    }

    fn mem_type(&self, bits: u32, want: Mem) -> Result<u32> {
        use vk::MemoryPropertyFlags as F;
        let (req, avoid) = match want {
            Mem::Device => (F::DEVICE_LOCAL, F::HOST_VISIBLE),
            Mem::DeviceVisible => (F::DEVICE_LOCAL | F::HOST_VISIBLE, F::empty()),
            Mem::Host => (F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL),
            Mem::Readback => (F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, F::DEVICE_LOCAL),
        };
        for i in 0..self.mem_props.memory_type_count {
            let f = self.mem_props.memory_types[i as usize].property_flags;
            if bits & (1 << i) != 0 && f.contains(req) && !f.intersects(avoid) {
                return Ok(i);
            }
        }
        bail!("no memory type for {:?}", req)
    }

    /// Bytes of VRAM the driver says this process can still allocate: in the
    /// main heap, and in the smaller host-visible heap (0 if there is none,
    /// e.g. with resizable BAR, where it is all one heap).
    pub fn vram_free(&self) -> (u64, u64) {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let props = p2.memory_properties;
        let n = props.memory_heap_count as usize;
        let heaps = props.memory_heaps;
        let free = |i: usize| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]);
        let mut local: Vec<usize> = (0..n).filter(|&i| heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).collect();
        local.sort_by_key(|&i| std::cmp::Reverse(heaps[i].size));
        let main = local.first().map_or(0, |&i| free(i));
        // the window must be reachable through a DEVICE_LOCAL | HOST_VISIBLE type
        let types = &props.memory_types[..props.memory_type_count as usize];
        let window = local.get(1).filter(|&&h| {
            types.iter().any(|t| t.heap_index as usize == h && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE))
        });
        (main, window.map_or(0, |&i| free(i)))
    }

    pub fn alloc(&self, size: u64, mem: Mem) -> Result<Buffer> {
        let size = size.max(16);
        unsafe {
            let buf = self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::TRANSFER_SRC,
                ),
                None,
            )?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let ti = self.mem_type(req.memory_type_bits, mem)?;
            let memh = self
                .device
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti), None)
                .with_context(|| format!("allocating {} MiB", size >> 20))?;
            self.own(Owned::Buffer(buf, memh));
            self.device.bind_buffer_memory(buf, memh, 0)?;
            let ptr = if mem == Mem::Device {
                std::ptr::null_mut()
            } else {
                self.device.map_memory(memh, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8
            };
            Ok(Buffer { buf, mem: memh, size, ptr })
        }
    }

    pub fn free(&self, b: Buffer) {
        self.owned
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|o| !matches!(o, Owned::Buffer(x, _) if *x == b.buf));
        unsafe {
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    pub fn kernel(&self, name: &'static str, spv: &[u8], n_bind: u32, spec: &[u32]) -> Result<Kernel> {
        unsafe {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
            let module = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let binds: Vec<_> = (0..n_bind)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&binds),
                None,
            )?;
            let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(128)];
            let sls = [set_layout];
            let layout = self
                .device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None)?;
            let entries: Vec<_> = (0..spec.len() as u32)
                .map(|i| vk::SpecializationMapEntry { constant_id: i, offset: i * 4, size: 4 })
                .collect();
            let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&si);
            let pipeline = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
                .map_err(|(_, e)| e)
                .with_context(|| format!("pipeline {name}"))?[0];
            self.device.destroy_shader_module(module, None);
            self.own(Owned::Kernel(pipeline, layout, set_layout));
            Ok(Kernel { pipeline, layout, n_bind, name })
        }
    }

    pub fn cmdbuf(&self) -> Result<vk::CommandBuffer> {
        unsafe {
            Ok(self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0])
        }
    }

    pub fn fence(&self) -> Result<vk::Fence> {
        let f = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        self.own(Owned::Fence(f));
        Ok(f)
    }

    pub fn query_pool(&self) -> Result<vk::QueryPool> {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MAX_TIMESTAMPS);
        let q = unsafe { self.device.create_query_pool(&info, None)? };
        self.own(Owned::QueryPool(q));
        Ok(q)
    }

    pub fn timestamps(&self, qp: vk::QueryPool, n: usize) -> Result<Vec<u64>> {
        let mut out = vec![0u64; n];
        unsafe {
            self.device.get_query_pool_results(qp, 0, &mut out, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
        }
        Ok(out)
    }

    pub fn submit(&self, cb: vk::CommandBuffer, fence: vk::Fence) -> Result<()> {
        unsafe {
            let cbs = [cb];
            self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)?;
        }
        Ok(())
    }

    pub fn wait(&self, fence: vk::Fence) -> Result<()> {
        unsafe {
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.reset_fences(&[fence])?;
        }
        Ok(())
    }

    /// Copy host bytes into a device buffer through a staging buffer.
    pub fn upload(&self, staging: &Buffer, dst: &Buffer, dst_off: u64, data: &[u8]) -> Result<()> {
        let cb = self.cmdbuf()?;
        // short-lived: created and destroyed here, not tracked
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let mut done = 0usize;
        while done < data.len() {
            let n = (data.len() - done).min(staging.size as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(data[done..].as_ptr(), staging.ptr, n);
                self.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
                self.device.cmd_copy_buffer(
                    cb,
                    staging.buf,
                    dst.buf,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: dst_off + done as u64, size: n as u64 }],
                );
                self.device.end_command_buffer(cb)?;
            }
            self.submit(cb, fence)?;
            self.wait(fence)?;
            done += n;
        }
        unsafe {
            self.device.free_command_buffers(self.pool, &[cb]);
            self.device.destroy_fence(fence, None);
        }
        Ok(())
    }
}

pub const MAX_TIMESTAMPS: u32 = 1024;

/// Command recorder: push-descriptor dispatches, barriers, optional GPU timestamps.
pub struct Rec<'a> {
    pub gpu: &'a Gpu,
    pub cb: vk::CommandBuffer,
    pub ts: Option<(vk::QueryPool, Vec<&'static str>)>,
}

impl<'a> Rec<'a> {
    pub fn begin(gpu: &'a Gpu, cb: vk::CommandBuffer, ts: Option<vk::QueryPool>) -> Result<Self> {
        unsafe {
            gpu.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            gpu.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            if let Some(qp) = ts {
                gpu.device.cmd_reset_query_pool(cb, qp, 0, MAX_TIMESTAMPS);
                gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            }
        }
        Ok(Self { gpu, cb, ts: ts.map(|q| (q, Vec::new())) })
    }

    pub fn dispatch(&mut self, k: &Kernel, bufs: &[BufRange], pc: &[u32], groups: [u32; 3]) {
        assert_eq!(bufs.len() as u32, k.n_bind, "kernel {} binding count", k.name);
        let d = &self.gpu.device;
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|b| [vk::DescriptorBufferInfo { buffer: b.buf, offset: b.off, range: b.len }])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, inf)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(inf)
            })
            .collect();
        unsafe {
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            self.gpu.pushd.cmd_push_descriptor_set(self.cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &writes);
            let bytes = std::slice::from_raw_parts(pc.as_ptr() as *const u8, pc.len() * 4);
            d.cmd_push_constants(self.cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
            if let Some((qp, names)) = &mut self.ts
                && (names.len() as u32) + 1 < MAX_TIMESTAMPS
            {
                names.push(k.name);
                d.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, names.len() as u32);
            }
        }
        // Profiling serialises everything so time can be attributed per kernel.
        if self.ts.is_some() {
            self.barrier();
        }
    }

    /// Make earlier shader writes visible to later dispatches. Dispatches
    /// between two barriers may overlap and must not depend on each other.
    pub fn barrier(&self) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    /// Buffer copy, ordered against the dispatches around it.
    pub fn copy(&mut self, src: BufRange, dst: BufRange, len: u64) {
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        let d = &self.gpu.device;
        let barrier = |s, d_, sa, da| unsafe {
            let mb = [vk::MemoryBarrier::default().src_access_mask(sa).dst_access_mask(da)];
            d.cmd_pipeline_barrier(self.cb, s, d_, vk::DependencyFlags::empty(), &mb, &[], &[]);
        };
        barrier(P::COMPUTE_SHADER, P::TRANSFER, A::SHADER_WRITE, A::TRANSFER_READ | A::TRANSFER_WRITE);
        unsafe {
            d.cmd_copy_buffer(self.cb, src.buf, dst.buf, &[vk::BufferCopy { src_offset: src.off, dst_offset: dst.off, size: len }]);
        }
        barrier(
            P::TRANSFER,
            P::COMPUTE_SHADER | P::TRANSFER | P::HOST,
            A::TRANSFER_WRITE,
            A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::HOST_READ,
        );
    }

    /// Several buffer copies under one pair of barriers: (src, dst, regions).
    pub fn copy_many(&mut self, copies: &[(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)]) {
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        let d = &self.gpu.device;
        let barrier = |s, d_, sa, da| unsafe {
            let mb = [vk::MemoryBarrier::default().src_access_mask(sa).dst_access_mask(da)];
            d.cmd_pipeline_barrier(self.cb, s, d_, vk::DependencyFlags::empty(), &mb, &[], &[]);
        };
        barrier(P::COMPUTE_SHADER, P::TRANSFER, A::SHADER_WRITE, A::TRANSFER_READ | A::TRANSFER_WRITE);
        for (src, dst, regions) in copies.iter().filter(|c| !c.2.is_empty()) {
            unsafe { d.cmd_copy_buffer(self.cb, *src, *dst, regions) };
        }
        barrier(
            P::TRANSFER,
            P::COMPUTE_SHADER | P::TRANSFER | P::HOST,
            A::TRANSFER_WRITE,
            A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::HOST_READ,
        );
    }

    /// Ends recording with a barrier that publishes shader writes to the host and
    /// to later submissions.
    pub fn end(self) -> Result<Option<Vec<&'static str>>> {
        let d = &self.gpu.device;
        unsafe {
            // Also covers the next submission, which reads the KV cache written here.
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ)];
            d.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
            d.end_command_buffer(self.cb)?;
        }
        Ok(self.ts.map(|(_, n)| n))
    }
}
