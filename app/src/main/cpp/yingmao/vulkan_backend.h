// Vulkan compute-бэкенд «Теневой кот»: GEMV (matvec) для q8/q4/f32 матриц на GPU.
// MVP: веса больших матриц живут в VRAM, активации (x/y) — маленькие host-visible буферы.
// Требует Vulkan 1.1 + заголовки Vulkan; включается -DYINGMAO_VULKAN.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <utility>

#include "cpu.h"
#include "shaders_spv.h"

#if defined(YINGMAO_VULKAN)
#include <vulkan/vulkan.h>

namespace ym {

struct VkMatBuf {
    VkBuffer wbuf = VK_NULL_HANDLE;
    VkDeviceMemory wmem = VK_NULL_HANDLE;
    VkBuffer sbuf = VK_NULL_HANDLE;
    VkDeviceMemory smem = VK_NULL_HANDLE;
    size_t wbytes = 0, sbytes = 0;
    int O = 0, I = 0;
    uint32_t nb = 0;
    WMode mode = WMode::F32;
};

enum VkPipe {
    P_Q8 = 0, P_Q4 = 1, P_F32 = 2, P_RMS = 3, P_ADD = 4, P_SILU = 5, P_FINAL = 6,
    P_QK = 7, P_ATTN = 8, P_CONV = 9, P_GLA = 10, P_COUNT = 11
};

class VkBackend {
public:
    ~VkBackend() { shutdown(); }
    VkBackend() {
        for (int i = 0; i < P_COUNT; i++) { shader_mods_[i] = VK_NULL_HANDLE; pipelines_[i] = VK_NULL_HANDLE; }
    }
    VkBackend(const VkBackend&) = delete;
    VkBackend& operator=(const VkBackend&) = delete;

    const std::string& name() const { return dev_name_; }
    bool ready() const { return device_ != VK_NULL_HANDLE; }
    bool device_ready() const { return device_ != VK_NULL_HANDLE; }

    bool init(std::string& err) {
        try {
            VkApplicationInfo app{};
            app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app.pApplicationName = "yingmao";
            app.apiVersion = VK_API_VERSION_1_1;
            VkInstanceCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            ici.pApplicationInfo = &app;
            VkResult r = vkCreateInstance(&ici, nullptr, &instance_);
            if (r != VK_SUCCESS) { err = "vkCreateInstance: " + std::to_string((int)r); return false; }

            uint32_t ndev = 0;
            vkEnumeratePhysicalDevices(instance_, &ndev, nullptr);
            if (ndev == 0) { err = "Vulkan: нет устройств"; return false; }
            std::vector<VkPhysicalDevice> devs(ndev);
            vkEnumeratePhysicalDevices(instance_, &ndev, devs.data());
            VkPhysicalDevice chosen = VK_NULL_HANDLE;
            uint32_t chosen_qf = 0;
            int best = -1;
            for (auto d : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(d, &props);
                uint32_t nqf = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(d, &nqf, nullptr);
                std::vector<VkQueueFamilyProperties> qfs(nqf);
                vkGetPhysicalDeviceQueueFamilyProperties(d, &nqf, qfs.data());
                uint32_t qf = 0xFFFFFFFFu;
                for (uint32_t i = 0; i < nqf; i++) {
                    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
                }
                if (qf == 0xFFFFFFFFu) continue;
                int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 10 : 1;
                if (score > best) { best = score; chosen = d; chosen_qf = qf; chosen_props_ = props; }
            }
            if (chosen == VK_NULL_HANDLE) { err = "Vulkan: нет устройства с compute-очередью"; return false; }
            phys_ = chosen;
            queue_family_ = chosen_qf;
            dev_name_ = std::string(chosen_props_.deviceName);
            VkPhysicalDeviceDriverProperties drv{};
            drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &drv;
            if (chosen_props_.apiVersion >= VK_API_VERSION_1_2) {
                auto fn = (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceProperties2");
                if (fn) {
                    fn(chosen, &p2);
                    if (drv.driverName[0]) dev_name_ += std::string(" (") + drv.driverName + ")";
                }
            }
            dev_type_ = chosen_props_.deviceType;

            float prio = 1.0f;
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = queue_family_;
            qci.queueCount = 1;
            qci.pQueuePriorities = &prio;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            r = vkCreateDevice(phys_, &dci, nullptr, &device_);
            if (r != VK_SUCCESS) { err = "vkCreateDevice: " + std::to_string((int)r); return false; }
            vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.queueFamilyIndex = queue_family_;
            cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_);
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = cmd_pool_;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            vkAllocateCommandBuffers(device_, &cbai, &cmd_);
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            vkCreateFence(device_, &fci, nullptr, &fence_);

            init_resources();
            init_pipelines();
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    void shutdown() {
        if (device_) vkDeviceWaitIdle(device_);
        for (auto& p : pipelines_) if (p) { vkDestroyPipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
        for (auto& s : shader_mods_) if (s) { vkDestroyShaderModule(device_, s, nullptr); s = VK_NULL_HANDLE; }
        if (pipe_layout_) { vkDestroyPipelineLayout(device_, pipe_layout_, nullptr); pipe_layout_ = VK_NULL_HANDLE; }
        if (dset_) { vkFreeDescriptorSets(device_, dpool_, 1, &dset_); dset_ = VK_NULL_HANDLE; }
        if (dpool_) { vkDestroyDescriptorPool(device_, dpool_, nullptr); dpool_ = VK_NULL_HANDLE; }
        if (dsl_) { vkDestroyDescriptorSetLayout(device_, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
        if (frame_pool_) { vkDestroyDescriptorPool(device_, frame_pool_, nullptr); frame_pool_ = VK_NULL_HANDLE; }
        for (auto& r : raws_) {
            if (r.map) vkUnmapMemory(device_, r.mem);
            if (r.buf) vkDestroyBuffer(device_, r.buf, nullptr);
            if (r.mem) vkFreeMemory(device_, r.mem, nullptr);
        }
        raws_.clear();
        for (auto& m : mats_) {
            if (m.wbuf) vkDestroyBuffer(device_, m.wbuf, nullptr);
            if (m.wmem) vkFreeMemory(device_, m.wmem, nullptr);
            if (m.sbuf) vkDestroyBuffer(device_, m.sbuf, nullptr);
            if (m.smem) vkFreeMemory(device_, m.smem, nullptr);
        }
        mats_.clear();
        free_host(x_buf_, x_mem_);
        free_host(y_buf_, y_mem_);
        if (fence_) { vkDestroyFence(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
        if (cmd_pool_) { vkDestroyCommandPool(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
        if (device_) { vkDestroyDevice(device_, nullptr); device_ = VK_NULL_HANDLE; }
        if (instance_) { vkDestroyInstance(instance_, nullptr); instance_ = VK_NULL_HANDLE; }
    }

    // Загружает матрицу в VRAM; возвращает id (-1 при ошибке).
    int upload(const QMat& m) {
        if (!device_ || m.O <= 0) return -1;
        VkMatBuf b;
        b.O = m.O; b.I = m.I; b.mode = m.mode; b.nb = (m.mode == WMode::F32) ? 0 : (uint32_t)(m.I / 32);
        const void* wdata = nullptr;
        const void* sdata = nullptr;
        if (m.mode == WMode::Q8) {
            b.wbytes = (size_t)m.O * m.I;
            b.sbytes = (size_t)m.O * b.nb * sizeof(float);
            wdata = m.q_ext ? (const void*)m.q_ext : (const void*)m.q.data();
            sdata = m.scale.data();
        } else if (m.mode == WMode::Q4) {
            b.wbytes = (size_t)m.O * (m.I / 2);
            b.sbytes = (size_t)m.O * b.nb * sizeof(float);
            wdata = m.q4.data();
            sdata = m.scale.data();
        } else {
            b.wbytes = (size_t)m.O * m.I * sizeof(float);
            b.sbytes = 4;
            wdata = m.f.data();
        }
        create_device_buffer(b.wbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, &b.wbuf, &b.wmem);
        create_device_buffer(b.sbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, &b.sbuf, &b.smem);
        upload_to_device(b.wbuf, wdata, b.wbytes);
        if (sdata) {
            upload_to_device(b.sbuf, sdata, b.sbytes);
        } else {
            float zero[1] = {0.0f};
            upload_to_device(b.sbuf, zero, 4);
        }
        mats_.push_back(b);
        return (int)mats_.size() - 1;
    }

    void matvec(float* y, int id, const float* x) {
        if (id < 0 || id >= (int)mats_.size()) throw std::runtime_error("Vulkan: неверный id матрицы");
        const auto& m = mats_[id];
        if ((size_t)m.I * 4 > x_cap_) {
            free_host(x_buf_, x_mem_);
            x_buf_ = alloc_host((size_t)m.I * 4, &x_mem_, &x_map_, &x_cap_);
        }
        if ((size_t)m.O * 4 > y_cap_) {
            free_host(y_buf_, y_mem_);
            y_buf_ = alloc_host((size_t)m.O * 4, &y_mem_, &y_map_, &y_cap_);
        }
        std::memcpy(x_map_, x, (size_t)m.I * sizeof(float));

        VkDescriptorBufferInfo wi{m.wbuf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo si{m.sbuf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo xi{x_buf_, 0, (size_t)m.I * sizeof(float)};
        VkDescriptorBufferInfo yi{y_buf_, 0, (size_t)m.O * sizeof(float)};
        VkDescriptorBufferInfo zi{raws_[zero_buf_].buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr[12]{};
        VkDescriptorBufferInfo* infos[12] = {&wi, &si, &xi, &yi, &zi, &zi, &zi, &zi, &zi, &zi, &zi, &zi};
        for (int k = 0; k < 12; k++) {
            wr[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[k].dstSet = dset_;
            wr[k].dstBinding = (uint32_t)k;
            wr[k].descriptorCount = 1;
            wr[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[k].pBufferInfo = infos[k];
        }
        vkUpdateDescriptorSets(device_, 12, wr, 0, nullptr);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkResetCommandBuffer(cmd_, 0));
        check(vkBeginCommandBuffer(cmd_, &bi));
        uint64_t t0 = m.mode == WMode::Q8 ? (uint64_t)P_Q8 : (m.mode == WMode::Q4 ? (uint64_t)P_Q4 : (uint64_t)P_F32);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[t0]);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &dset_, 0, nullptr);
        uint32_t pc[4] = {(uint32_t)m.O, (uint32_t)m.I, m.nb, 0};
        vkCmdPushConstants(cmd_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd_, (uint32_t)m.O, 1, 1);
        check(vkEndCommandBuffer(cmd_));

        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd_;
        vkResetFences(device_, 1, &fence_);
        check(vkQueueSubmit(queue_, 1, &sub, fence_));
        check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX));
        std::memcpy(y, y_map_, (size_t)m.O * sizeof(float));
    }

    // ---------------- Полностью GPU-путь: произвольные буферы и один command buffer на токен
    struct RawBuf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        size_t size = 0;
        void* map = nullptr;
        bool host = false;
    };
    int create_raw(size_t bytes, bool host_visible) {
        if (bytes < 4) bytes = 4;
        bytes = (bytes + 255) / 256 * 256;
        RawBuf r;
        r.size = bytes;
        r.host = host_visible;
        if (host_visible) {
            create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &r.buf, &r.mem);
            check(vkMapMemory(device_, r.mem, 0, VK_WHOLE_SIZE, 0, &r.map));
        } else {
            create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &r.buf, &r.mem);
        }
        raws_.push_back(r);
        return (int)raws_.size() - 1;
    }
    VkBuffer raw_b(int id) const { return raws_[id].buf; }
    void upload_raw(int id, const void* data, size_t bytes) {
        auto& r = raws_[id];
        if (r.host) std::memcpy(r.map, data, bytes);
        else upload_to_device(r.buf, data, bytes);
    }
    void download_raw(int id, void* out, size_t bytes) {
        auto& r = raws_[id];
        if (r.host) { std::memcpy(out, r.map, bytes); return; }
        VkBuffer stg = VK_NULL_HANDLE;
        VkDeviceMemory stg_mem = VK_NULL_HANDLE;
        create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stg, &stg_mem);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkResetCommandBuffer(cmd_, 0));
        check(vkBeginCommandBuffer(cmd_, &bi));
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cmd_, r.buf, stg, 1, &cp);
        check(vkEndCommandBuffer(cmd_));
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd_;
        check(vkQueueSubmit(queue_, 1, &sub, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue_));
        void* p = nullptr;
        check(vkMapMemory(device_, stg_mem, 0, bytes, 0, &p));
        std::memcpy(out, p, bytes);
        vkUnmapMemory(device_, stg_mem);
        vkDestroyBuffer(device_, stg, nullptr);
        vkFreeMemory(device_, stg_mem, nullptr);
    }
    // Копия device->host внутри уже записанного command buffer (без отдельного submit).
    void copy_raw(int dst, int src, size_t bytes) {
        auto& d = raws_[dst];
        auto& r = raws_[src];
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cmd_, r.buf, d.buf, 1, &cp);
    }
    void read_host_raw(int id, void* out, size_t bytes) {
        auto& r = raws_[id];
        if (!r.host || !r.map) throw std::runtime_error("read_host_raw: буфер не host-visible");
        std::memcpy(out, r.map, bytes);
    }
    void free_mat(int id) {
        if (id < 0 || id >= (int)mats_.size()) return;
        vkDeviceWaitIdle(device_);
        auto& m = mats_[id];
        if (m.wbuf) { vkDestroyBuffer(device_, m.wbuf, nullptr); m.wbuf = VK_NULL_HANDLE; }
        if (m.wmem) { vkFreeMemory(device_, m.wmem, nullptr); m.wmem = VK_NULL_HANDLE; }
        if (m.sbuf) { vkDestroyBuffer(device_, m.sbuf, nullptr); m.sbuf = VK_NULL_HANDLE; }
        if (m.smem) { vkFreeMemory(device_, m.smem, nullptr); m.smem = VK_NULL_HANDLE; }
        m.wbytes = m.sbytes = 0;
    }
    VkBuffer mat_w(int id) const { return mats_[id].wbuf; }
    VkBuffer mat_s(int id) const { return mats_[id].sbuf; }

    void fill_zero(const std::vector<int>& ids) {
        if (ids.empty()) return;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkResetCommandBuffer(cmd_, 0));
        check(vkBeginCommandBuffer(cmd_, &bi));
        for (int id : ids) vkCmdFillBuffer(cmd_, raws_[id].buf, 0, VK_WHOLE_SIZE, 0);
        check(vkEndCommandBuffer(cmd_));
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd_;
        check(vkQueueSubmit(queue_, 1, &sub, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue_));
    }

    void frame_begin() {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkResetCommandBuffer(cmd_, 0));
        check(vkBeginCommandBuffer(cmd_, &bi));
        VkMemoryBarrier hb{};
        hb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &hb, 0, nullptr, 0, nullptr);
    }
    void frame_dispatch(int pipe, const std::vector<VkBuffer>& bufs, const void* pc, uint32_t pc_size,
                        uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        std::vector<VkBuffer> keybufs(bufs.begin(), bufs.begin() + std::min<size_t>(bufs.size(), 12));
        auto key = std::make_pair(pipe, keybufs);
        VkDescriptorSet ds = VK_NULL_HANDLE;
        auto itds = ds_cache_.find(key);
        if (itds != ds_cache_.end()) {
            ds = itds->second;
        } else {
            VkDescriptorSetLayout layouts[1] = {dsl_};
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = frame_pool_;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = layouts;
            check(vkAllocateDescriptorSets(device_, &ai, &ds));
            uint32_t n = (uint32_t)keybufs.size();
            VkDescriptorBufferInfo bi[12];
            VkWriteDescriptorSet wr[12]{};
            for (uint32_t k = 0; k < n; k++) {
                bi[k] = {keybufs[k], 0, VK_WHOLE_SIZE};
                wr[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr[k].dstSet = ds;
                wr[k].dstBinding = k;
                wr[k].descriptorCount = 1;
                wr[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wr[k].pBufferInfo = &bi[k];
            }
            if (n) vkUpdateDescriptorSets(device_, n, wr, 0, nullptr);
            ds_cache_.emplace(std::move(key), ds);
        }
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[pipe]);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
        vkCmdDispatch(cmd_, gx, gy, gz);
    }
    void frame_end() {
        check(vkEndCommandBuffer(cmd_));
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd_;
        vkResetFences(device_, 1, &fence_);
        check(vkQueueSubmit(queue_, 1, &sub, fence_));
        check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX));
    }

private:
    static void check(VkResult r) {
        if (r != VK_SUCCESS) throw std::runtime_error("Vulkan error " + std::to_string((int)r));
    }
    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            // Для host-буферов берём системную кэшируемую RAM (HOST_CACHED), а не VRAM/BAR:
            // чтение/запись с CPU идут на полной скорости памяти, а не по PCIe.
            const VkMemoryPropertyFlags cand[3] = {
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                props,
            };
            for (int c = 0; c < 3; c++) {
                for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
                    if (!(bits & (1u << i))) continue;
                    VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
                    if ((f & cand[c]) != cand[c]) continue;
                    if (c < 2 && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
                    return i;
                }
            }
        }
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
        throw std::runtime_error("Vulkan: подходящий тип памяти не найден");
    }
    void create_buffer(size_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer* buf, VkDeviceMemory* mem) const {
        if (size == 0) size = 4;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bci, nullptr, buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, *buf, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_mem(req.memoryTypeBits, props);
        check(vkAllocateMemory(device_, &ai, nullptr, mem));
        check(vkBindBufferMemory(device_, *buf, *mem, 0));
    }
    void create_device_buffer(size_t size, VkBufferUsageFlags usage, VkBuffer* buf, VkDeviceMemory* mem) const {
        create_buffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf, mem);
    }
    void upload_to_device(VkBuffer dst, const void* data, size_t size) {
        VkBuffer stg = VK_NULL_HANDLE;
        VkDeviceMemory stg_mem = VK_NULL_HANDLE;
        create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stg, &stg_mem);
        void* p = nullptr;
        check(vkMapMemory(device_, stg_mem, 0, size, 0, &p));
        std::memcpy(p, data, size);
        vkUnmapMemory(device_, stg_mem);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkCommandBuffer cb = cmd_;
        check(vkResetCommandBuffer(cb, 0));
        check(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy cp{0, 0, size};
        vkCmdCopyBuffer(cb, stg, dst, 1, &cp);
        check(vkEndCommandBuffer(cb));
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cb;
        check(vkQueueSubmit(queue_, 1, &sub, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue_));
        vkDestroyBuffer(device_, stg, nullptr);
        vkFreeMemory(device_, stg_mem, nullptr);
    }
    VkBuffer alloc_host(size_t bytes, VkDeviceMemory* mem, void** mapped, size_t* cap) {
        VkBuffer b = VK_NULL_HANDLE;
        create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &b, mem);
        check(vkMapMemory(device_, *mem, 0, VK_WHOLE_SIZE, 0, mapped));
        *cap = bytes;
        return b;
    }
    void free_host(VkBuffer& b, VkDeviceMemory& m) {
        if (m) { vkUnmapMemory(device_, m); vkFreeMemory(device_, m, nullptr); m = VK_NULL_HANDLE; }
        if (b) { vkDestroyBuffer(device_, b, nullptr); b = VK_NULL_HANDLE; }
    }
    void init_resources() {
        VkDescriptorSetLayoutBinding b[12]{};
        for (int k = 0; k < 12; k++) {
            b[k].binding = (uint32_t)k;
            b[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[k].descriptorCount = 1;
            b[k].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        dsl_ci_ = VkDescriptorSetLayoutCreateInfo{};
        dsl_ci_.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci_.bindingCount = 12;
        dsl_ci_.pBindings = b;
        check(vkCreateDescriptorSetLayout(device_, &dsl_ci_, nullptr, &dsl_));

        VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psz;
        check(vkCreateDescriptorPool(device_, &dpci, nullptr, &dpool_));

        VkDescriptorPoolSize fpsz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12 * 16384};
        VkDescriptorPoolCreateInfo fpci{};
        fpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        fpci.maxSets = 16384;
        fpci.poolSizeCount = 1;
        fpci.pPoolSizes = &fpsz;
        check(vkCreateDescriptorPool(device_, &fpci, nullptr, &frame_pool_));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkDescriptorSetLayout layouts[1] = {dsl_};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = layouts;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(device_, &plci, nullptr, &pipe_layout_));

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dpool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = layouts;
        check(vkAllocateDescriptorSets(device_, &dsai, &dset_));

        x_buf_ = alloc_host(65536 * 4, &x_mem_, &x_map_, &x_cap_);
        y_buf_ = alloc_host(65536 * 4, &y_mem_, &y_map_, &y_cap_);
        zero_buf_ = create_raw(64, true);
        std::memset(raws_[zero_buf_].map, 0, 64);
    }

    void init_pipelines() {
        const uint32_t* spv[P_COUNT] = {spv_matvec_q8, spv_matvec_q4, spv_matvec_f32, spv_rmsnorm, spv_add,
                                        spv_silu_mul, spv_final_add, spv_qk_prep, spv_attn_full, spv_conv_gelu, spv_gla_core};
        size_t sizes[P_COUNT] = {spv_matvec_q8_size, spv_matvec_q4_size, spv_matvec_f32_size, spv_rmsnorm_size, spv_add_size,
                                 spv_silu_mul_size, spv_final_add_size, spv_qk_prep_size, spv_attn_full_size, spv_conv_gelu_size, spv_gla_core_size};
        for (int i = 0; i < P_COUNT; i++) {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = sizes[i];
            smci.pCode = spv[i];
            check(vkCreateShaderModule(device_, &smci, nullptr, &shader_mods_[i]));
            VkComputePipelineCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pci.stage.module = shader_mods_[i];
            pci.stage.pName = "main";
            pci.layout = pipe_layout_;
            check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pci, nullptr, &pipelines_[i]));
        }
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkPhysicalDeviceProperties chosen_props_{};
    VkPhysicalDeviceType dev_type_ = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    std::string dev_name_;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dsl_ci_{};
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet dset_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    std::map<std::pair<int, std::vector<VkBuffer>>, VkDescriptorSet> ds_cache_;
    VkDescriptorPool frame_pool_ = VK_NULL_HANDLE;
    VkShaderModule shader_mods_[P_COUNT];
    VkPipeline pipelines_[P_COUNT];
    std::vector<VkMatBuf> mats_;
    std::vector<RawBuf> raws_;
    int zero_buf_ = -1;
    VkBuffer x_buf_ = VK_NULL_HANDLE, y_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory x_mem_ = VK_NULL_HANDLE, y_mem_ = VK_NULL_HANDLE;
    void* x_map_ = nullptr;
    void* y_map_ = nullptr;
    size_t x_cap_ = 0, y_cap_ = 0;
};

}  // namespace ym
#else  // !YINGMAO_VULKAN — заглушка, чтобы движок собирался без Vulkan
namespace ym {
enum VkPipe {
    P_Q8 = 0, P_Q4 = 1, P_F32 = 2, P_RMS = 3, P_ADD = 4, P_SILU = 5, P_FINAL = 6,
    P_QK = 7, P_ATTN = 8, P_CONV = 9, P_GLA = 10, P_COUNT = 11
};

class VkBackend {
public:
    using VkBuffer = int;
    bool init(std::string&) { return false; }
    void shutdown() {}
    bool ready() const { return false; }
    bool device_ready() const { return false; }
    const std::string& name() const { return empty_; }
    int upload(const QMat&) { return -1; }
    void free_mat(int) {}
    void matvec(float*, int, const float*) {}
    int create_raw(size_t, bool) { return -1; }
    VkBuffer raw_b(int) const { return -1; }
    VkBuffer mat_w(int) const { return -1; }
    VkBuffer mat_s(int) const { return -1; }
    void upload_raw(int, const void*, size_t) {}
    void download_raw(int, void*, size_t) {}
    void copy_raw(int, int, size_t) {}
    void read_host_raw(int, void*, size_t) {}
    void fill_zero(const std::vector<int>&) {}
    void frame_begin() {}
    void frame_dispatch(int, const std::vector<VkBuffer>&, const void*, uint32_t, uint32_t) {}
    void frame_end() {}
private:
    std::string empty_;
};
}  // namespace ym
#endif  // YINGMAO_VULKAN
