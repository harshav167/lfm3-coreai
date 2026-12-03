import CoreAI
import Foundation
import Metal
import Synchronization

public struct LFM3SamplingConfig: Sendable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    public var minP: Float
    public var repetitionPenalty: Float
    public var maxTokens: Int

    public init(
        temperature: Float = 0.0,
        topP: Float = 1.0,
        topK: Int = 50,
        minP: Float = 0.0,
        repetitionPenalty: Float = 1.0,
        maxTokens: Int = 1024
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.maxTokens = maxTokens
    }

    public static let greedy = LFM3SamplingConfig(
        temperature: 0.0, topP: 1.0, topK: 1, minP: 0.0, repetitionPenalty: 1.0, maxTokens: 1024
    )
    public static let upstreamThinking = LFM3SamplingConfig(
        temperature: 0.1, topP: 1.0, topK: 50, minP: 0.0, repetitionPenalty: 1.1, maxTokens: 8192
    )
}

/// Snapshot of the 320 KB conv state + KV cursor for instant multi-turn prefix reuse.
public struct LFM3StateCheckpoint: Sendable {
    public let prefixTokens: [Int32]
    public let convStateBytes: Data
}

/// Depth-3 backpressure gate matching Apple's `CoreAIPipelinedEngine`.
private final class PipelineGate: Sendable {
    private struct State {
        var inFlight = 0
        var waiters: [CheckedContinuation<Void, Never>] = []
    }
    private let capacity: Int
    private let state = Mutex(State())

    init(capacity: Int) { self.capacity = capacity }

    func acquire() async {
        let immediate = state.withLock { s -> Bool in
            if s.inFlight < capacity { s.inFlight += 1; return true }
            return false
        }
        if immediate { return }
        await withCheckedContinuation { cont in
            let go = state.withLock { s -> Bool in
                if s.inFlight < capacity { s.inFlight += 1; return true }
                s.waiters.append(cont)
                return false
            }
            if go { cont.resume() }
        }
    }

    func release() {
        let waiter = state.withLock { s -> CheckedContinuation<Void, Never>? in
            if !s.waiters.isEmpty { return s.waiters.removeFirst() }
            s.inFlight -= 1
            return nil
        }
        waiter?.resume()
    }
}

/// 2-stage 64-threadgroup parallel Metal argmax (~20 us across all 40 M4 Max GPU cores).
private let argmaxMetalSource = """
#include <metal_stdlib>
using namespace metal;

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device int* part_idx [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_groups [[threadgroups_per_grid]]
) {
    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    uint total_threads = tg_size * num_groups;
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = gid * tg_size + tid; i < vocab_size; i += total_threads) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { part_val[gid] = s_val[0]; part_idx[gid] = s_idx[0]; }
}

kernel void argmax_f16_stage1(
    device const half* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device int* part_idx [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_groups [[threadgroups_per_grid]]
) {
    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    uint total_threads = tg_size * num_groups;
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = gid * tg_size + tid; i < vocab_size; i += total_threads) {
        float v = float(logits[i]);
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { part_val[gid] = s_val[0]; part_idx[gid] = s_idx[0]; }
}

kernel void argmax_stage2(
    device const float* part_val [[buffer(0)]],
    device const int* part_idx [[buffer(1)]],
    device int* out_token [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[64];
    threadgroup int s_idx[64];
    s_val[tid] = tid < count ? part_val[tid] : -INFINITY;
    s_idx[tid] = tid < count ? part_idx[tid] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { out_token[0] = s_idx[0]; }
}
"""

/// Direct `CoreAI.framework` depth-3 GPU-pipelined LFM3 decoder (`ComputeStream` + `MTLBuffer` + GPU argmax).
///
/// Key optimizations:
/// - All KV cache, conv state, position IDs, multimodal splice, logits, and hidden buffers are owned `MTLBuffer`s
///   bound via `InferenceFunction.AsyncValue` / `AsyncMutableValue` (ZERO `NDArray` COW copies per token!)
/// - `ComputeStream(commandQueue:)` shares the Metal command queue with our 256-thread GPU argmax shader
/// - Depth-3 GPU pipelining keeps up to 3 decode steps + 3 argmax kernels in flight concurrently without CPU stalls
/// - Pre-populated `[0, 1, ..., maxContextTokens - 1]` position buffer requires ZERO writes per decode token
/// - `320 KB` conv-state `checkpoint()` / `restore()` via direct `memcpy` for instant multi-turn prefix reuse.
public final class LFM3StatefulDecoder: @unchecked Sendable {
    public static let hiddenSize = 2048
    public static let vocabSize = 128_000
    public static let numAttentionLayers = 11
    public static let numKVHeads = 4
    public static let headDim = 128
    public static let numConvLayers = 13
    public static let convStateWidth = 6
    public static let prefillChunk = 64
    private static let pipelineDepth = 3

    public let emitHidden: Bool
    public let maxContextTokens: Int
    public let loadSeconds: Double

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let computeStream: ComputeStream
    private let argmaxStage1Pipeline: MTLComputePipelineState
    private let argmaxStage2Pipeline: MTLComputePipelineState
    private let argmaxPartValBuffer: MTLBuffer
    private let argmaxPartIdxBuffer: MTLBuffer

    private let model: AIModel
    private let mainFn: InferenceFunction
    private let prefillFn: InferenceFunction
    private let mutex = AsyncMutex()

    private let keyStateDesc: NDArrayDescriptor
    private let valStateDesc: NDArrayDescriptor
    private let convStateDesc: NDArrayDescriptor
    private let logitsDesc: NDArrayDescriptor
    private let hiddenDesc: NDArrayDescriptor?
    private let logitsScalarType: NDArray.ScalarType
    private let hiddenScalarType: NDArray.ScalarType

    // Persistent owned MTLBuffers (zero COW)
    private var keyCacheBuffer: MTLBuffer
    private var valueCacheBuffer: MTLBuffer
    private var kvStrides: [Int]
    private var kvCapacity: Int

    private let convStateBuffer: MTLBuffer
    private let convStrides: [Int]
    private let convByteCount: Int

    private let cachePosBuffer: MTLBuffer
    private let zeroMMBuffer: MTLBuffer
    private let zeroMaskBuffer: MTLBuffer

    // Rotating depth-3 decode buffers
    private let decodeTokenBuffers: [MTLBuffer]
    private let decodeLogitsBuffers: [MTLBuffer]
    private let decodeHiddenBuffers: [MTLBuffer]
    private let decodeLogitsStrides: [Int]
    private let decodeHiddenStrides: [Int]

    // Dedicated S=1 multimodal splice + S=64 prefill buffers
    private let stepMMBuffer: MTLBuffer
    private let stepMaskBuffer: MTLBuffer
    private let prefillIDsBuffer: MTLBuffer
    private let prefillPosBuffer: MTLBuffer
    private let prefillMMBuffer: MTLBuffer
    private let prefillMaskBuffer: MTLBuffer
    private let prefillLogitsBuffer: MTLBuffer
    private let prefillHiddenBuffer: MTLBuffer
    private let prefillLogitsStrides: [Int]
    private let prefillHiddenStrides: [Int]

    public private(set) var cursor: Int = 0
    private var lastPrefillSlot: Int = 0

    public init(
        aimodelURL: URL,
        computeUnit: LFM3ComputeUnit = .gpu,
        emitHidden: Bool = true,
        maxContextTokens: Int = 32_768,
        initialKVCapacity: Int = 1024
    ) async throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let cmdQ = dev.makeCommandQueue() else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to initialize Metal device/queue"])
        }
        self.device = dev
        self.queue = cmdQ
        self.computeStream = ComputeStream(commandQueue: cmdQ)
        self.emitHidden = emitHidden
        self.maxContextTokens = maxContextTokens

        let t0 = ContinuousClock.now
        let opts = computeUnit.specializationOptions(expectFrequentReshapes: true)
        let (mdl, fns) = try await loadCoreAIModelAndFunctions(
            at: aimodelURL,
            options: opts,
            functionNames: ["main", "prefill"]
        )
        let dt = ContinuousClock.now - t0
        self.loadSeconds = Double(dt.components.seconds) + Double(dt.components.attoseconds) / 1e18
        self.model = mdl
        self.mainFn = fns["main"]!
        self.prefillFn = fns["prefill"]!

        let mDesc = mainFn.descriptor
        guard case .ndArray(let kDesc) = mDesc.stateDescriptor(of: "keyCache"),
              case .ndArray(let vDesc) = mDesc.stateDescriptor(of: "valueCache"),
              case .ndArray(let cDesc) = mDesc.stateDescriptor(of: "convState"),
              case .ndArray(let lDesc) = mDesc.outputDescriptor(of: "logits") else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 11, userInfo: [NSLocalizedDescriptionKey: "Unexpected decoder function descriptors"])
        }
        self.keyStateDesc = kDesc
        self.valStateDesc = vDesc
        self.convStateDesc = cDesc
        self.logitsDesc = lDesc
        self.logitsScalarType = lDesc.scalarType

        if emitHidden, case .ndArray(let hDesc) = mDesc.outputDescriptor(of: "hidden") {
            self.hiddenDesc = hDesc
            self.hiddenScalarType = hDesc.scalarType
        } else {
            self.hiddenDesc = nil
            self.hiddenScalarType = .float32
        }

        // Compile 2-stage 64-threadgroup Metal argmax shaders matching the model's exact logits scalarType
        let lib = try await dev.makeLibrary(source: argmaxMetalSource, options: nil)
        let fn1Name = (self.logitsScalarType == .float16) ? "argmax_f16_stage1" : "argmax_f32_stage1"
        guard let kFn1 = lib.makeFunction(name: fn1Name),
              let kFn2 = lib.makeFunction(name: "argmax_stage2") else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 12, userInfo: [NSLocalizedDescriptionKey: "Missing Metal argmax kernels"])
        }
        self.argmaxStage1Pipeline = try await dev.makeComputePipelineState(function: kFn1)
        self.argmaxStage2Pipeline = try await dev.makeComputePipelineState(function: kFn2)
        self.argmaxPartValBuffer = Self.allocZeroBuffer(dev, bytes: 64 * MemoryLayout<Float>.size)
        self.argmaxPartIdxBuffer = Self.allocZeroBuffer(dev, bytes: 64 * MemoryLayout<Int32>.size)

        // Allocate KV cache MTLBuffers with Core AI preferredStrides
        let cap = max(512, initialKVCapacity)
        let kvShape = [Self.numAttentionLayers, 1, Self.numKVHeads, cap, Self.headDim]
        let kvRes = kDesc.resolvingDynamicDimensions(kvShape)
        self.kvCapacity = cap
        self.kvStrides = kvRes.preferredStrides
        let kvBytes = max(kvRes.minimumByteCount, 64)
        self.keyCacheBuffer = Self.allocZeroBuffer(dev, bytes: kvBytes)
        self.valueCacheBuffer = Self.allocZeroBuffer(dev, bytes: kvBytes)

        // Allocate fixed 320 KB convState MTLBuffer
        let convShape = [Self.numConvLayers, 1, Self.hiddenSize, Self.convStateWidth]
        let convRes = cDesc.resolvingDynamicDimensions(convShape)
        self.convStrides = convRes.preferredStrides
        self.convByteCount = max(convRes.minimumByteCount, 64)
        self.convStateBuffer = Self.allocZeroBuffer(dev, bytes: self.convByteCount)

        // Pre-populate position_ids buffer [0, 1, ..., maxContextTokens - 1] ONCE
        let posBytes = max(maxContextTokens * MemoryLayout<Int32>.size, 64)
        self.cachePosBuffer = Self.allocZeroBuffer(dev, bytes: posBytes)
        let posPtr = self.cachePosBuffer.contents().bindMemory(to: Int32.self, capacity: maxContextTokens)
        for i in 0..<maxContextTokens { posPtr[i] = Int32(i) }

        // Pre-allocated zero multimodal buffers for text-only S=1 decode steps
        self.zeroMMBuffer = Self.allocZeroBuffer(dev, bytes: max(Self.hiddenSize * 2, 64))
        self.zeroMaskBuffer = Self.allocZeroBuffer(dev, bytes: 64)
        self.stepMMBuffer = Self.allocZeroBuffer(dev, bytes: max(Self.hiddenSize * 2, 64))
        self.stepMaskBuffer = Self.allocZeroBuffer(dev, bytes: 64)

        // Rotating depth-3 decode token / logits / hidden MTLBuffers
        let lRes = lDesc.resolvingDynamicDimensions([1, 1, Self.vocabSize])
        self.decodeLogitsStrides = lRes.preferredStrides
        let lBytes = max(lRes.minimumByteCount, 64)

        let hRes = self.hiddenDesc?.resolvingDynamicDimensions([1, 1, Self.hiddenSize])
        self.decodeHiddenStrides = hRes?.preferredStrides ?? [Self.hiddenSize, Self.hiddenSize, 1]
        let hBytes = max(hRes?.minimumByteCount ?? (Self.hiddenSize * 4), 64)

        var tokBufs: [MTLBuffer] = []
        var logBufs: [MTLBuffer] = []
        var hidBufs: [MTLBuffer] = []
        for _ in 0..<Self.pipelineDepth {
            tokBufs.append(Self.allocZeroBuffer(dev, bytes: 64))
            logBufs.append(Self.allocZeroBuffer(dev, bytes: lBytes))
            hidBufs.append(Self.allocZeroBuffer(dev, bytes: hBytes))
        }
        self.decodeTokenBuffers = tokBufs
        self.decodeLogitsBuffers = logBufs
        self.decodeHiddenBuffers = hidBufs

        // Prefill S=64 buffers
        let pfDesc = prefillFn.descriptor
        guard case .ndArray(let pfLogDesc) = pfDesc.outputDescriptor(of: "logits") else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 13, userInfo: [NSLocalizedDescriptionKey: "Missing prefill logits descriptor"])
        }
        let pfLogRes = pfLogDesc.resolvingDynamicDimensions([1, 1, Self.vocabSize])
        self.prefillLogitsStrides = pfLogRes.preferredStrides
        self.prefillLogitsBuffer = Self.allocZeroBuffer(dev, bytes: max(pfLogRes.minimumByteCount, 64))
        if emitHidden, case .ndArray(let pfHidDesc) = pfDesc.outputDescriptor(of: "hidden") {
            let pfHidRes = pfHidDesc.resolvingDynamicDimensions([1, 1, Self.hiddenSize])
            self.prefillHiddenStrides = pfHidRes.preferredStrides
            self.prefillHiddenBuffer = Self.allocZeroBuffer(dev, bytes: max(pfHidRes.minimumByteCount, 64))
        } else {
            self.prefillHiddenStrides = [Self.hiddenSize, Self.hiddenSize, 1]
            self.prefillHiddenBuffer = Self.allocZeroBuffer(dev, bytes: max(Self.hiddenSize * 4, 64))
        }
        self.prefillIDsBuffer = Self.allocZeroBuffer(dev, bytes: max(Self.prefillChunk * 4, 64))
        self.prefillPosBuffer = Self.allocZeroBuffer(dev, bytes: max((maxContextTokens + Self.prefillChunk) * 4, 64))
        self.prefillMMBuffer = Self.allocZeroBuffer(dev, bytes: max(Self.prefillChunk * Self.hiddenSize * 2, 64))
        self.prefillMaskBuffer = Self.allocZeroBuffer(dev, bytes: max(Self.prefillChunk * 4, 64))
    }

    private static func allocZeroBuffer(_ device: MTLDevice, bytes: Int) -> MTLBuffer {
        let buf = device.makeBuffer(length: max(bytes, 64), options: .storageModeShared)!
        memset(buf.contents(), 0, buf.length)
        return buf
    }

    private func drainQueueLocked() async {
        guard let cb = queue.makeCommandBuffer() else { return }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            cb.addCompletedHandler { _ in cont.resume() }
            cb.commit()
        }
    }

    public func reset() async {
        await mutex.withLock {
            await self.drainQueueLocked()
            self.cursor = 0
            memset(self.keyCacheBuffer.contents(), 0, self.keyCacheBuffer.length)
            memset(self.valueCacheBuffer.contents(), 0, self.valueCacheBuffer.length)
            memset(self.convStateBuffer.contents(), 0, self.convStateBuffer.length)
        }
    }

    /// Capture the 320 KB conv state at the current cursor via instant `memcpy`.
    public func checkpoint(tokens: [Int32]) async -> LFM3StateCheckpoint {
        await mutex.withLock {
            await self.drainQueueLocked()
            let data = Data(bytes: self.convStateBuffer.contents(), count: self.convByteCount)
            return LFM3StateCheckpoint(prefixTokens: tokens, convStateBytes: data)
        }
    }

    /// Rewind KV cursor and restore the 320 KB conv state via instant `memcpy` (zero KV copy!).
    public func restore(checkpoint: LFM3StateCheckpoint) async {
        await mutex.withLock {
            await self.drainQueueLocked()
            self.cursor = checkpoint.prefixTokens.count
            checkpoint.convStateBytes.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(self.convStateBuffer.contents(), base, min(self.convByteCount, checkpoint.convStateBytes.count))
                }
            }
        }
    }

    private func ensureCapacityLocked(needed: Int) async throws {
        guard needed <= maxContextTokens else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Sequence length \(needed) exceeds maxContextTokens \(maxContextTokens)"
            ])
        }
        guard needed > kvCapacity else { return }
        await drainQueueLocked()
        var newCap = kvCapacity
        while newCap < needed { newCap = min(maxContextTokens, newCap * 2) }

        let oldCap = kvCapacity
        let oldStrides = kvStrides
        let newShape = [Self.numAttentionLayers, 1, Self.numKVHeads, newCap, Self.headDim]
        let newRes = keyStateDesc.resolvingDynamicDimensions(newShape)
        let newStrides = newRes.preferredStrides
        let newK = Self.allocZeroBuffer(device, bytes: max(newRes.minimumByteCount, 64))
        let newV = Self.allocZeroBuffer(device, bytes: max(newRes.minimumByteCount, 64))

        let copyTokens = min(cursor, oldCap)
        if copyTokens > 0 {
            let oldKPtr = keyCacheBuffer.contents().bindMemory(to: UInt16.self, capacity: keyCacheBuffer.length / 2)
            let oldVPtr = valueCacheBuffer.contents().bindMemory(to: UInt16.self, capacity: valueCacheBuffer.length / 2)
            let newKPtr = newK.contents().bindMemory(to: UInt16.self, capacity: newK.length / 2)
            let newVPtr = newV.contents().bindMemory(to: UInt16.self, capacity: newV.length / 2)
            let rowElems = copyTokens * Self.headDim
            for l in 0..<Self.numAttentionLayers {
                for h in 0..<Self.numKVHeads {
                    let srcOff = l * oldStrides[0] + h * oldStrides[2]
                    let dstOff = l * newStrides[0] + h * newStrides[2]
                    memcpy(newKPtr.advanced(by: dstOff), oldKPtr.advanced(by: srcOff), rowElems * 2)
                    memcpy(newVPtr.advanced(by: dstOff), oldVPtr.advanced(by: srcOff), rowElems * 2)
                }
            }
        }
        self.keyCacheBuffer = newK
        self.valueCacheBuffer = newV
        self.kvStrides = newStrides
        self.kvCapacity = newCap
    }

    private func encodeStepToStreamLocked(
        fn: InferenceFunction,
        inputs: [String: InferenceFunction.AsyncValue],
        logitsBuffer: MTLBuffer,
        logitsStrides: [Int],
        hiddenBuffer: MTLBuffer,
        hiddenStrides: [Int]
    ) throws {
        let kvShape = [Self.numAttentionLayers, 1, Self.numKVHeads, kvCapacity, Self.headDim]
        var kState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: keyCacheBuffer, byteOffset: 0,
            scalarType: .float16, shape: kvShape, strides: kvStrides
        )
        var vState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: valueCacheBuffer, byteOffset: 0,
            scalarType: .float16, shape: kvShape, strides: kvStrides
        )
        var cState = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: convStateBuffer, byteOffset: 0,
            scalarType: .float16,
            shape: [Self.numConvLayers, 1, Self.hiddenSize, Self.convStateWidth],
            strides: convStrides
        )
        var states = InferenceFunction.AsyncMutableViews()
        states.insert(&kState, for: "keyCache")
        states.insert(&vState, for: "valueCache")
        states.insert(&cState, for: "convState")

        var logOut = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: logitsBuffer, byteOffset: 0,
            scalarType: logitsScalarType, shape: [1, 1, Self.vocabSize], strides: logitsStrides
        )
        var hidOut = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: hiddenBuffer, byteOffset: 0,
            scalarType: hiddenScalarType, shape: [1, 1, Self.hiddenSize], strides: hiddenStrides
        )
        if emitHidden && hiddenDesc != nil {
            var outputs = InferenceFunction.AsyncMutableViews()
            outputs.insert(&logOut, for: "logits")
            outputs.insert(&hidOut, for: "hidden")
            _ = try fn.encode(inputs: inputs, states: consume states, outputViews: consume outputs, to: computeStream)
        } else {
            var outputs = InferenceFunction.AsyncMutableViews()
            outputs.insert(&logOut, for: "logits")
            _ = try fn.encode(inputs: inputs, states: consume states, outputViews: consume outputs, to: computeStream)
        }
    }

    private func encodeGPUArgmaxLocked(
        logitsBuffer: MTLBuffer,
        outTokenBuffer: MTLBuffer,
        onComplete: (@Sendable (Int32) -> Void)? = nil
    ) throws {
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 14, userInfo: [NSLocalizedDescriptionKey: "Failed to create Metal command buffer/encoder"])
        }
        var vSize = UInt32(Self.vocabSize)
        var nGroups = UInt32(64)
        enc.setComputePipelineState(argmaxStage1Pipeline)
        enc.setBuffer(logitsBuffer, offset: 0, index: 0)
        enc.setBuffer(argmaxPartValBuffer, offset: 0, index: 1)
        enc.setBuffer(argmaxPartIdxBuffer, offset: 0, index: 2)
        enc.setBytes(&vSize, length: MemoryLayout<UInt32>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(argmaxStage2Pipeline)
        enc.setBuffer(argmaxPartValBuffer, offset: 0, index: 0)
        enc.setBuffer(argmaxPartIdxBuffer, offset: 0, index: 1)
        enc.setBuffer(outTokenBuffer, offset: 0, index: 2)
        enc.setBytes(&nGroups, length: MemoryLayout<UInt32>.size, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        if let cbDone = onComplete {
            nonisolated(unsafe) let tokBuf = outTokenBuffer
            cb.addCompletedHandler { _ in
                let tok = tokBuf.contents().load(as: Int32.self)
                cbDone(tok)
            }
        }
        cb.commit()
    }

    private func readBufferAsFloats(_ buf: MTLBuffer, count: Int, scalarType: NDArray.ScalarType) -> [Float] {
        if scalarType == .float16 {
            let ptr = buf.contents().bindMemory(to: Float16.self, capacity: count)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count { out[i] = Float(ptr[i]) }
            return out
        }
        let ptr = buf.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    /// Prefill a prompt using S=64 `--pad-tail` chunks via `ComputeStream` + zero-copy `MTLBuffer` states.
    public func prefill(
        tokenIDs: [Int32],
        mmEmbedsByPosition: [Int: [Float]] = [:]
    ) async throws -> (logits: [Float], hidden: [Float]?) {
        guard !tokenIDs.isEmpty else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 2, userInfo: [NSLocalizedDescriptionKey: "Empty prompt"])
        }
        return try await mutex.withLock {
            let totalNew = tokenIDs.count
            let chunk = Self.prefillChunk
            let paddedTotal = ((totalNew + chunk - 1) / chunk) * chunk
            try await self.ensureCapacityLocked(needed: self.cursor + paddedTotal + 8)

            var pos = 0
            var usedPrefill = false
            while pos < totalNew {
                let take = min(chunk, totalNew - pos)
                if take == 1 && pos == totalNew - 1 {
                    let step = try await self.runStepLocked(tokenID: tokenIDs[pos], mmEmbed: mmEmbedsByPosition[pos])
                    return step
                }
                // Wait only if re-using prefill input buffers between consecutive chunks
                if pos > 0 { await self.drainQueueLocked() }

                let idPtr = self.prefillIDsBuffer.contents().bindMemory(to: Int32.self, capacity: chunk)
                let mmPtr = self.prefillMMBuffer.contents().bindMemory(to: Float16.self, capacity: chunk * Self.hiddenSize)
                let maskPtr = self.prefillMaskBuffer.contents().bindMemory(to: Int32.self, capacity: chunk)
                memset(idPtr, 0, chunk * 4)
                memset(mmPtr, 0, chunk * Self.hiddenSize * 2)
                memset(maskPtr, 0, chunk * 4)

                for i in 0..<take {
                    idPtr[i] = tokenIDs[pos + i]
                    if let vec = mmEmbedsByPosition[pos + i] {
                        maskPtr[i] = 1
                        let base = i * Self.hiddenSize
                        for j in 0..<Self.hiddenSize { mmPtr[base + j] = Float16(vec[j]) }
                    }
                }
                let seqLen = self.cursor + chunk
                let posPtr = self.prefillPosBuffer.contents().bindMemory(to: Int32.self, capacity: seqLen)
                for i in 0..<(self.cursor + take) { posPtr[i] = Int32(i) }
                for i in (self.cursor + take)..<seqLen { posPtr[i] = -1 }

                let inputs: [String: InferenceFunction.AsyncValue] = [
                    "input_ids": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillIDsBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, chunk], strides: [chunk, 1]
                    ),
                    "position_ids": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillPosBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, seqLen], strides: [seqLen, 1]
                    ),
                    "mm_embeds": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillMMBuffer, byteOffset: 0, scalarType: .float16,
                        shape: [1, chunk, Self.hiddenSize], strides: [chunk * Self.hiddenSize, Self.hiddenSize, 1]
                    ),
                    "mm_mask": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillMaskBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, chunk], strides: [chunk, 1]
                    ),
                ]
                try self.encodeStepToStreamLocked(
                    fn: self.prefillFn,
                    inputs: inputs,
                    logitsBuffer: self.prefillLogitsBuffer,
                    logitsStrides: self.prefillLogitsStrides,
                    hiddenBuffer: self.prefillHiddenBuffer,
                    hiddenStrides: self.prefillHiddenStrides
                )
                self.cursor += take
                pos += take
                usedPrefill = true
            }
            // Seed decodeTokenBuffers[0] via GPU argmax too so pipelined decode can start immediately!
            if usedPrefill {
                try self.encodeGPUArgmaxLocked(logitsBuffer: self.prefillLogitsBuffer, outTokenBuffer: self.decodeTokenBuffers[0])
            }
            await self.drainQueueLocked()
            let logits = self.readBufferAsFloats(self.prefillLogitsBuffer, count: Self.vocabSize, scalarType: self.logitsScalarType)
            let hidden = (self.emitHidden && self.hiddenDesc != nil)
                ? self.readBufferAsFloats(self.prefillHiddenBuffer, count: Self.hiddenSize, scalarType: self.hiddenScalarType)
                : nil
            return (logits, hidden)
        }
    }

    /// Fast prefill that skips CPU logits readback entirely (seeds `decodeTokenBuffers[0]` on GPU for pipelined greedy decode!).
    public func prefillForPipelinedDecode(
        tokenIDs: [Int32],
        mmEmbedsByPosition: [Int: [Float]] = [:]
    ) async throws -> Int32 {
        guard !tokenIDs.isEmpty else {
            throw NSError(domain: "LFM3StatefulDecoder", code: 2, userInfo: [NSLocalizedDescriptionKey: "Empty prompt"])
        }
        return try await mutex.withLock {
            let totalNew = tokenIDs.count
            let chunk = Self.prefillChunk
            let paddedTotal = ((totalNew + chunk - 1) / chunk) * chunk
            try await self.ensureCapacityLocked(needed: self.cursor + paddedTotal + 16)

            var pos = 0
            while pos < totalNew {
                let take = min(chunk, totalNew - pos)
                if pos > 0 { await self.drainQueueLocked() }
                let idPtr = self.prefillIDsBuffer.contents().bindMemory(to: Int32.self, capacity: chunk)
                let mmPtr = self.prefillMMBuffer.contents().bindMemory(to: Float16.self, capacity: chunk * Self.hiddenSize)
                let maskPtr = self.prefillMaskBuffer.contents().bindMemory(to: Int32.self, capacity: chunk)
                memset(idPtr, 0, chunk * 4)
                memset(mmPtr, 0, chunk * Self.hiddenSize * 2)
                memset(maskPtr, 0, chunk * 4)
                for i in 0..<take {
                    idPtr[i] = tokenIDs[pos + i]
                    if let vec = mmEmbedsByPosition[pos + i] {
                        maskPtr[i] = 1
                        let base = i * Self.hiddenSize
                        for j in 0..<Self.hiddenSize { mmPtr[base + j] = Float16(vec[j]) }
                    }
                }
                let seqLen = self.cursor + chunk
                let posPtr = self.prefillPosBuffer.contents().bindMemory(to: Int32.self, capacity: seqLen)
                for i in 0..<(self.cursor + take) { posPtr[i] = Int32(i) }
                for i in (self.cursor + take)..<seqLen { posPtr[i] = -1 }

                let inputs: [String: InferenceFunction.AsyncValue] = [
                    "input_ids": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillIDsBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, chunk], strides: [chunk, 1]
                    ),
                    "position_ids": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillPosBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, seqLen], strides: [seqLen, 1]
                    ),
                    "mm_embeds": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillMMBuffer, byteOffset: 0, scalarType: .float16,
                        shape: [1, chunk, Self.hiddenSize], strides: [chunk * Self.hiddenSize, Self.hiddenSize, 1]
                    ),
                    "mm_mask": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.prefillMaskBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, chunk], strides: [chunk, 1]
                    ),
                ]
                try self.encodeStepToStreamLocked(
                    fn: self.prefillFn,
                    inputs: inputs,
                    logitsBuffer: self.prefillLogitsBuffer,
                    logitsStrides: self.prefillLogitsStrides,
                    hiddenBuffer: self.prefillHiddenBuffer,
                    hiddenStrides: self.prefillHiddenStrides
                )
                self.cursor += take
                pos += take
            }
            try self.encodeGPUArgmaxLocked(logitsBuffer: self.prefillLogitsBuffer, outTokenBuffer: self.decodeTokenBuffers[0])
            await self.drainQueueLocked()
            return self.decodeTokenBuffers[0].contents().load(as: Int32.self)
        }
    }

    /// True depth-3 GPU-pipelined greedy decode: encodes `mainFn` + Metal GPU argmax back-to-back with ZERO CPU stalls!
    /// Caller must have called `prefill` or `prefillForPipelinedDecode` (or pass `seedToken`).
    public func decodeGreedyPipelined(
        seedToken: Int32,
        maxTokens: Int,
        stopToken: Int32? = LFM3Tokenizer.eosID,
        onToken: (@Sendable (Int32) -> Void)? = nil
    ) async throws -> [Int32] {
        guard maxTokens > 0 else { return [] }
        return try await mutex.withLock {
            try await self.ensureCapacityLocked(needed: self.cursor + maxTokens + 8)
            self.decodeTokenBuffers[0].contents().storeBytes(of: seedToken, as: Int32.self)

            let gate = PipelineGate(capacity: Self.pipelineDepth)
            let stopFlag = Mutex(false)
            let collected = Mutex<[Int32]>([])

            for stepIdx in 0..<maxTokens {
                if stopFlag.withLock({ $0 }) { break }
                await gate.acquire()
                if stopFlag.withLock({ $0 }) {
                    gate.release()
                    break
                }

                let inSlot = stepIdx % Self.pipelineDepth
                let outSlot = (stepIdx + 1) % Self.pipelineDepth
                let seqLen = self.cursor + 1

                let inputs: [String: InferenceFunction.AsyncValue] = [
                    "input_ids": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.decodeTokenBuffers[inSlot], byteOffset: 0, scalarType: .int32,
                        shape: [1, 1], strides: [1, 1]
                    ),
                    "position_ids": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.cachePosBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, seqLen], strides: [seqLen, 1]
                    ),
                    "mm_embeds": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.zeroMMBuffer, byteOffset: 0, scalarType: .float16,
                        shape: [1, 1, Self.hiddenSize], strides: [Self.hiddenSize, Self.hiddenSize, 1]
                    ),
                    "mm_mask": unsafe InferenceFunction.AsyncValue(
                        unsafeBuffer: self.zeroMaskBuffer, byteOffset: 0, scalarType: .int32,
                        shape: [1, 1], strides: [1, 1]
                    ),
                ]
                try self.encodeStepToStreamLocked(
                    fn: self.mainFn,
                    inputs: inputs,
                    logitsBuffer: self.decodeLogitsBuffers[inSlot],
                    logitsStrides: self.decodeLogitsStrides,
                    hiddenBuffer: self.decodeHiddenBuffers[inSlot],
                    hiddenStrides: self.decodeHiddenStrides
                )
                self.cursor += 1

                try self.encodeGPUArgmaxLocked(
                    logitsBuffer: self.decodeLogitsBuffers[inSlot],
                    outTokenBuffer: self.decodeTokenBuffers[outSlot]
                ) { nextTok in
                    let alreadyStopped = stopFlag.withLock { stopped -> Bool in
                        if stopped { return true }
                        if let st = stopToken, nextTok == st {
                            stopped = true
                            return true
                        }
                        return false
                    }
                    if !alreadyStopped {
                        collected.withLock { $0.append(nextTok) }
                        onToken?(nextTok)
                    }
                    gate.release()
                }
            }

            await self.drainQueueLocked()
            return collected.withLock { $0 }
        }
    }

    /// Run a single S=1 decode step (text token OR spliced multimodal/audio-frame embedding) returning CPU logits + hidden.
    public func step(tokenID: Int32, mmEmbed: [Float]? = nil) async throws -> (logits: [Float], hidden: [Float]?) {
        try await mutex.withLock {
            try await self.runStepLocked(tokenID: tokenID, mmEmbed: mmEmbed)
        }
    }

    private func runStepLocked(tokenID: Int32, mmEmbed: [Float]?) async throws -> (logits: [Float], hidden: [Float]?) {
        try await ensureCapacityLocked(needed: cursor + 2)
        let seqLen = cursor + 1

        decodeTokenBuffers[0].contents().storeBytes(of: tokenID, as: Int32.self)
        let mmBuf: MTLBuffer
        let maskBuf: MTLBuffer
        if let vec = mmEmbed {
            let mmPtr = stepMMBuffer.contents().bindMemory(to: Float16.self, capacity: Self.hiddenSize)
            for j in 0..<Self.hiddenSize { mmPtr[j] = Float16(vec[j]) }
            stepMaskBuffer.contents().storeBytes(of: Int32(1), as: Int32.self)
            mmBuf = stepMMBuffer
            maskBuf = stepMaskBuffer
        } else {
            mmBuf = zeroMMBuffer
            maskBuf = zeroMaskBuffer
        }

        let inputs: [String: InferenceFunction.AsyncValue] = [
            "input_ids": unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: decodeTokenBuffers[0], byteOffset: 0, scalarType: .int32,
                shape: [1, 1], strides: [1, 1]
            ),
            "position_ids": unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: cachePosBuffer, byteOffset: 0, scalarType: .int32,
                shape: [1, seqLen], strides: [seqLen, 1]
            ),
            "mm_embeds": unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: mmBuf, byteOffset: 0, scalarType: .float16,
                shape: [1, 1, Self.hiddenSize], strides: [Self.hiddenSize, Self.hiddenSize, 1]
            ),
            "mm_mask": unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: maskBuf, byteOffset: 0, scalarType: .int32,
                shape: [1, 1], strides: [1, 1]
            ),
        ]
        try encodeStepToStreamLocked(
            fn: mainFn,
            inputs: inputs,
            logitsBuffer: decodeLogitsBuffers[0],
            logitsStrides: decodeLogitsStrides,
            hiddenBuffer: decodeHiddenBuffers[0],
            hiddenStrides: decodeHiddenStrides
        )
        self.cursor += 1
        await drainQueueLocked()

        let logits = readBufferAsFloats(decodeLogitsBuffers[0], count: Self.vocabSize, scalarType: logitsScalarType)
        let hidden = (emitHidden && hiddenDesc != nil)
            ? readBufferAsFloats(decodeHiddenBuffers[0], count: Self.hiddenSize, scalarType: hiddenScalarType)
            : nil
        return (logits, hidden)
    }

    /// Sample next token from logits with repetition penalty, temperature, top-k, top-p, and min-p.
    public static func sampleToken(
        logits rawLogits: [Float],
        history: [Int32],
        config: LFM3SamplingConfig
    ) -> Int32 {
        var logits = rawLogits
        if config.repetitionPenalty != 1.0 && !history.isEmpty {
            let p = config.repetitionPenalty
            for tok in Set(history) {
                let idx = Int(tok)
                if idx >= 0 && idx < logits.count {
                    logits[idx] = logits[idx] > 0 ? (logits[idx] / p) : (logits[idx] * p)
                }
            }
        }
        if config.temperature <= 0.0 || config.topK == 1 {
            var bestIdx = 0
            var bestVal = -Float.infinity
            for i in 0..<logits.count where logits[i] > bestVal {
                bestVal = logits[i]; bestIdx = i
            }
            return Int32(bestIdx)
        }
        let invT = 1.0 / config.temperature
        let k = min(max(1, config.topK), logits.count)
        var pairs = logits.enumerated().map { ($0.offset, $0.element * invT) }
        pairs.sort { $0.1 > $1.1 }
        if k < pairs.count { pairs = Array(pairs.prefix(k)) }

        let maxL = pairs[0].1
        var probs = pairs.map { ($0.0, exp($0.1 - maxL)) }
        let sumExp = probs.reduce(Float(0)) { $0 + $1.1 }
        probs = probs.map { ($0.0, $0.1 / sumExp) }

        if config.minP > 0.0 {
            let thresh = probs[0].1 * config.minP
            probs = probs.filter { $0.1 >= thresh }
        }
        if config.topP < 1.0 {
            var cum: Float = 0
            var kept: [(Int, Float)] = []
            for item in probs {
                kept.append(item)
                cum += item.1
                if cum >= config.topP { break }
            }
            probs = kept
        }
        let total = probs.reduce(Float(0)) { $0 + $1.1 }
        let r = Float.random(in: 0..<total)
        var acc: Float = 0
        for item in probs {
            acc += item.1
            if acc >= r { return Int32(item.0) }
        }
        return Int32(probs[0].0)
    }

    public static func readFloatArray(from arr: NDArray) -> [Float] {
        let total = arr.shape.reduce(1, *)
        if arr.scalarType == .float16 {
            return arr.view(as: Float16.self).withUnsafePointer { ptr, _, _ in
                (0..<total).map { Float(ptr[$0]) }
            }
        }
        return arr.view(as: Float.self).withUnsafePointer { ptr, _, _ in
            Array(UnsafeBufferPointer(start: ptr, count: total))
        }
    }
}

/// Shared Core AI Vision Encoder runner (`vision.aimodel`) for both LFM3-Omni and LFM3-VL.
public final class LFM3VisionRunner: @unchecked Sendable {
    private let model: AIModel
    private let fn: InferenceFunction
    private let mutex = AsyncMutex()

    public init(aimodelURL: URL, computeUnit: LFM3ComputeUnit = .gpu) async throws {
        let opts = computeUnit.specializationOptions(expectFrequentReshapes: true)
        let (mdl, fns) = try await loadCoreAIModelAndFunctions(at: aimodelURL, options: opts, functionNames: ["main"])
        self.model = mdl
        self.fn = fns["main"]!
    }

    /// Encode one frame pair `(1, hM, wM, 4, 1536)` -> `[[Float]]` (`hM * wM` vectors of dim 2048).
    public func encode(frame: LFM3VisionFrameInput) async throws -> [[Float]] {
        try await mutex.withLock {
            let p16 = frame.patches.map { Float16($0) }
            let (cos16, sin16) = LFM3VisionPreprocessor.computeAxialRoPE2D(hM: frame.hM, wM: frame.wM)
            let inputs: [String: NDArray] = [
                "patches": NDArray(scalars: p16, shape: [1, frame.hM, frame.wM, 4, 1536]),
                "rope_cos": NDArray(scalars: cos16, shape: [1, frame.hM, frame.wM, 4, 64]),
                "rope_sin": NDArray(scalars: sin16, shape: [1, frame.hM, frame.wM, 4, 64]),
            ]
            var out = try await self.fn.run(inputs: inputs)
            guard let visArr = out.remove("vision_embeds")?.ndArray else {
                throw NSError(domain: "LFM3VisionRunner", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing vision_embeds"])
            }
            let flat = LFM3StatefulDecoder.readFloatArray(from: visArr)
            let n = frame.numTokens
            var rows: [[Float]] = []
            rows.reserveCapacity(n)
            for i in 0..<n {
                let s = i * 2048
                rows.append(Array(flat[s..<(s + 2048)]))
            }
            return rows
        }
    }
}
