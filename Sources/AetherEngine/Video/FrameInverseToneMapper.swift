// The GPU stages are not built for the simulator.
#if !targetEnvironment(simulator)
import CoreMedia
import CoreVideo
import Foundation
import Metal

/// Reel fork: the SDR to HDR stage (`LoadOptions.sdrToHDR`). Three kernels per frame on one command buffer:
///
/// 1. `sdrToHDRLumaMap`: the picture's linear luminance averaged (and its maximum kept) over blocks of 8 to
///    32 pixels, about 120 blocks across.
/// 2. `sdrToHDRFrameStats`: one threadgroup reduces the map to the frame's average light level and its
///    log-average, smoothed over about half a second in a state buffer that lives with the stage, and
///    snapped on a scene cut.
/// 3. `sdrToHDRConvert`: one thread per 2x2 block. Each pixel is debanded where its surroundings are
///    flat (four taps on a ring of 8 to 15 pixels, as flash3kyuu does), decoded with BT.1886 (gamma 2.4),
///    moved from its own primaries into BT.2020 without stretching the gamut, and its luminance expanded
///    by `SDRToHDRCurve`. The pixel's peak sits between the area peak and the highlight peak depending
///    on how much brighter it is than its neighbourhood (the map, upsampled joint-bilaterally so a bright
///    area's edge does not glow); a bright frame lowers the area peak. The gain is applied to all three
///    channels (hue and saturation kept), highlights get a little chroma back away from skin hues, and
///    a channel past the peak is pulled toward the pixel's luminance rather than clipped. Out as PQ or HLG
///    BT.2020 Y'CbCr, 10-bit video range, with TPDF dither.
///
/// The output carries BT.2020 / PQ (or HLG) / BT.2020 tags and, for PQ, HDR10 metadata that states the
/// highlight peak, so the display fits the rest. The budget and failure rules are the tone mapper's.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class FrameInverseToneMapper: @unchecked Sendable {

    struct Stats: Equatable, Sendable {
        var framesProcessed = 0
        var failures = 0
        var meanMs = 0.0
        var maxMs = 0.0
    }

    enum Event: Sendable {
        case processed(SDRToHDRStatus)
        case disabled(reason: String, stats: Stats)
    }

    static let budgetWindow = FrameUpscaler.budgetWindow
    static let budgetFraction = FrameUpscaler.budgetFraction
    static let maxConsecutiveFailures = FrameUpscaler.maxConsecutiveFailures
    static let timingLines = 10
    static let outputFormat = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange

    let plan: SDRToHDRPlan

    var onEvent: (@Sendable (Event) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onEvent }
        set { stateLock.lock(); _onEvent = newValue; stateLock.unlock() }
    }

    var disabledReason: String? { stateLock.lock(); defer { stateLock.unlock() }; return _disabledReason }
    var delivered: SDRToHDRStatus? { stateLock.lock(); defer { stateLock.unlock() }; return _delivered }
    var stats: Stats { stateLock.lock(); defer { stateLock.unlock() }; return _stats }

    /// Switches the expansion on or off on the playing picture. The change fades over
    /// `Self.fadeSeconds`; the output stays an HDR signal either way, so the display does not switch mode.
    var enabled: Bool {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _enabled }
        set { stateLock.lock(); _enabled = newValue; stateLock.unlock() }
    }

    /// How long a switch fades, in seconds.
    static let fadeSeconds = 0.35

    private let stateLock = NSLock()
    private var _onEvent: (@Sendable (Event) -> Void)?
    private var _disabledReason: String?
    private var _delivered: SDRToHDRStatus?
    private var _stats = Stats()
    private var _enabled: Bool
    /// How far the expansion is applied, 0 (SDR) to 1, moving toward `enabled` a frame at a time.
    private var amount: Float

    private let processLock = NSLock()
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let configuredInterval: Double
    private var frameInterval: Double
    private var recentPTS: [Double] = []
    private var resources: Resources?
    private var frameIndex: UInt32 = 0
    private var recentMs: [Double] = []
    private var totalMs = 0.0
    private var timingLinesLogged = 0
    private var consecutiveFailures = 0
    private var lastPassThroughNote: String?
    private var isDisabled = false
    private var backgroundRefusalNoted = false

    init(plan: SDRToHDRPlan, frameInterval: Double, enabled: Bool = true,
         device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.plan = plan
        _enabled = enabled
        amount = enabled ? 1 : 0
        self.device = device
        queue = device?.makeCommandQueue()
        configuredInterval = frameInterval
        self.frameInterval = frameInterval
    }

    func process(_ input: CVPixelBuffer, pts: CMTime) -> CVPixelBuffer? {
        let start = DispatchTime.now().uptimeNanoseconds
        switch begin(input, pts: pts) {
        case .passThrough, .later, .drop: return nil
        case let .ready(output): return output
        case let .gpu(work, complete):
            work.commandBuffer.commit()
            work.commandBuffer.waitUntilCompleted()
            return complete(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
    }

    func begin(_ input: CVPixelBuffer, pts: CMTime) -> PipelinedFrameStage.Begun {
        processLock.lock()
        defer { processLock.unlock() }
        guard !isDisabled else { return .passThrough }
        if pts.isNumeric {
            recentPTS = FrameUpscaler.recentPTS(recentPTS, adding: pts.seconds)
            frameInterval = FrameUpscaler.liveInterval(deltas: FrameUpscaler.framePeriods(recentPTS),
                                                       configured: configuredInterval)
        }
        let format = CVPixelBufferGetPixelFormatType(input)
        guard FrameChain.supportedFormats.contains(format) else {
            notePassThrough("pixel format \(format) is not 8 or 10-bit 4:2:0")
            return .passThrough
        }
        let transfer = CVBufferCopyAttachment(input, kCVImageBufferTransferFunctionKey, nil) as? String
        if transfer == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String
            || transfer == kCVImageBufferTransferFunction_ITU_R_2100_HLG as String {
            notePassThrough("the frame is already HDR")
            return .passThrough
        }
        let picture = FrameUpscaler.pictureRegion(of: input)
        guard picture.width % 2 == 0, picture.height % 2 == 0, picture.width >= 16, picture.height >= 16 else {
            notePassThrough("picture \(picture.width)x\(picture.height) is odd or tiny")
            return .passThrough
        }
        do {
            let res = try resourcesFor(width: picture.width, height: picture.height)
            let (output, work) = try encode(input, picture: picture, format: format, res: res)
            attach(from: input, to: output)
            lastPassThroughNote = nil
            let delivered = UncheckedSendable(output)
            let status = SDRToHDRStatus(plan: plan, enabled: enabled)
            return .gpu(work) { [weak self] holdMs in
                self?.complete(work, output: delivered.value, status: status, holdMs: holdMs)
            }
        } catch {
            recordFailure(error)
            return .passThrough
        }
    }

    // MARK: - Encoding

    private func encode(_ input: CVPixelBuffer, picture: FrameUpscaler.PictureRegion, format: OSType,
                        res: Resources) throws -> (CVPixelBuffer, EncodedGPUWork) {
        res.io.flush()
        let tenBit = format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        frameIndex &+= 1
        let target: Float = enabled ? 1 : 0
        let step = Float(max(frameInterval, 0.001) / Self.fadeSeconds)
        amount = target > amount ? min(target, amount + step) : max(target, amount - step)
        var params = SDRToHDRKernelParams(
            plan: plan, picture: picture, mapWidth: res.mapWidth, mapHeight: res.mapHeight, block: res.block,
            frameIndex: frameIndex, tenBit: tenBit, videoRange: videoRange, matrix: UpscaleMatrix.of(input),
            primaries: SDRToHDRPrimaries.of(input), frameInterval: frameInterval, amount: amount)

        var pooled: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, res.pool, &pooled)
        guard status == kCVReturnSuccess, let output = pooled else { throw SDRToHDRStageError("output buffer: \(status)") }

        let lease = res.io.lease()
        guard let iy = res.io.texture(input, plane: 0, format: tenBit ? .r16Unorm : .r8Unorm, in: lease),
              let ic = res.io.texture(input, plane: 1, format: tenBit ? .rg16Unorm : .rg8Unorm, in: lease),
              let oy = res.io.texture(output, plane: 0, format: .r16Unorm, in: lease),
              let oc = res.io.texture(output, plane: 1, format: .rg16Unorm, in: lease)
        else { throw SDRToHDRStageError("plane textures") }

        guard let queue, let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw SDRToHDRStageError("no command buffer")
        }
        let size = MemoryLayout<SDRToHDRKernelParams>.size
        enc.setComputePipelineState(res.kernels.lumaMap)
        enc.setBytes(&params, length: size, index: 0)
        enc.setTexture(iy, index: 0)
        enc.setTexture(res.map, index: 1)
        res.io.dispatch(enc, grid: (width: res.mapWidth, height: res.mapHeight), threadgroup: MTLSize(width: 8, height: 8, depth: 1))

        enc.setComputePipelineState(res.kernels.frameStats)
        enc.setBytes(&params, length: size, index: 0)
        enc.setBuffer(res.state, offset: 0, index: 1)
        enc.setTexture(res.map, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: SDRToHDRKernels.statsThreads, height: 1, depth: 1))

        enc.setComputePipelineState(res.kernels.convert)
        enc.setBytes(&params, length: size, index: 0)
        enc.setBuffer(res.state, offset: 0, index: 1)
        enc.setTexture(iy, index: 0)
        enc.setTexture(ic, index: 1)
        enc.setTexture(res.map, index: 2)
        enc.setTexture(oy, index: 3)
        enc.setTexture(oc, index: 4)
        res.io.dispatch(enc, grid: (width: picture.width / 2, height: picture.height / 2),
                        threadgroup: MTLSize(width: 16, height: 8, depth: 1))
        enc.endEncoding()
        return (output, EncodedGPUWork(commandBuffer: cb, textures: lease) { status, error in
            SDRToHDRStageError("command buffer \(status.rawValue): \(error.map { "\($0)" } ?? "no error")", underlying: error)
        })
    }

    /// The input's attachments minus its geometry and colour keys, then the HDR signal's.
    private func attach(from input: CVPixelBuffer, to output: CVPixelBuffer) {
        CVBufferRemoveAllAttachments(output)
        let dropped = FrameChainOutputAttachments.inputGeometryKeys.union([
            kCVImageBufferColorPrimariesKey as String, kCVImageBufferTransferFunctionKey as String,
            kCVImageBufferYCbCrMatrixKey as String, kCVImageBufferGammaLevelKey as String,
            kCVImageBufferICCProfileKey as String, kCVImageBufferChromaLocationTopFieldKey as String,
            kCVImageBufferChromaLocationBottomFieldKey as String,
            kCVImageBufferMasteringDisplayColorVolumeKey as String, kCVImageBufferContentLightLevelInfoKey as String,
        ])
        if let attachments = CVBufferCopyAttachments(input, .shouldPropagate) as? [String: Any] {
            CVBufferSetAttachments(output, attachments.filter { !dropped.contains($0.key) } as CFDictionary,
                                   .shouldPropagate)
        }
        let transfer = plan.signal == .hdr10
            ? kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ : kCVImageBufferTransferFunction_ITU_R_2100_HLG
        CVBufferSetAttachment(output, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(output, kCVImageBufferTransferFunctionKey, transfer, .shouldPropagate)
        CVBufferSetAttachment(output, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(output, kCVImageBufferChromaLocationTopFieldKey, kCVImageBufferChromaLocation_Center, .shouldPropagate)
        CVBufferSetAttachment(output, kCVImageBufferChromaLocationBottomFieldKey, kCVImageBufferChromaLocation_Center, .shouldPropagate)
        if plan.signal == .hdr10 {
            let peak = plan.curve.highlightPeakNits
            let metadata = HDR10StaticMetadata(maxCLL: Int(peak.rounded()),
                                               maxFALL: Int(plan.curve.areaPeakNits.rounded()),
                                               masteringPeakNits: peak, masteringMinNits: 0.0001)
            CVBufferSetAttachment(output, kCVImageBufferMasteringDisplayColorVolumeKey,
                                  metadata.masteringDisplayColorVolume as CFData, .shouldPropagate)
            CVBufferSetAttachment(output, kCVImageBufferContentLightLevelInfoKey,
                                  metadata.contentLightLevel as CFData, .shouldPropagate)
        }
    }

    // MARK: - Resources

    private final class Resources {
        let io: MetalFrameIO
        let kernels: SDRToHDRKernels
        let map: MTLTexture
        let state: MTLBuffer
        let pool: CVPixelBufferPool
        let width: Int, height: Int
        let mapWidth: Int, mapHeight: Int, block: Int

        init(device: MTLDevice, width: Int, height: Int) throws {
            guard let io = MetalFrameIO(device: device) else { throw SDRToHDRStageError("no Metal texture cache") }
            self.io = io
            kernels = try SDRToHDRKernels.shared(for: device)
            self.width = width
            self.height = height
            block = SDRToHDRKernelParams.block(forWidth: width)
            mapWidth = (width + block - 1) / block
            mapHeight = (height + block - 1) / block
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float, width: mapWidth,
                                                                height: mapHeight, mipmapped: false)
            desc.usage = [.shaderRead, .shaderWrite]
            desc.storageMode = .private
            guard let map = device.makeTexture(descriptor: desc) else { throw SDRToHDRStageError("luminance map") }
            self.map = map
            guard let state = device.makeBuffer(length: MemoryLayout<SDRToHDRKernelState>.stride,
                                                options: .storageModeShared) else {
                throw SDRToHDRStageError("state buffer")
            }
            memset(state.contents(), 0, state.length)
            self.state = state
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: FrameInverseToneMapper.outputFormat,
                kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
                kCVPixelBufferMetalCompatibilityKey as String: true,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            ]
            var pool: CVPixelBufferPool?
            let status = CVPixelBufferPoolCreate(
                kCFAllocatorDefault, [kCVPixelBufferPoolMinimumBufferCountKey as String: 4] as CFDictionary,
                attrs as CFDictionary, &pool)
            guard status == kCVReturnSuccess, let pool else { throw SDRToHDRStageError("output pool: \(status)") }
            self.pool = pool
        }
    }

    private func resourcesFor(width: Int, height: Int) throws -> Resources {
        if let resources, resources.width == width, resources.height == height { return resources }
        guard let device else { throw SDRToHDRStageError("no Metal device") }
        let rebuilt = resources != nil
        let built = try Resources(device: device, width: width, height: height)
        resources = built
        EngineLog.emit(String(format: "[SDRToHDR] stage %@ for %dx%d: %@, %@, knee %.2f, highlights %g nit, "
                              + "areas %g nit, map %dx%d of %d px blocks",
                              rebuilt ? "rebuilt" : "built", width, height, plan.signal.rawValue,
                              plan.strength.rawValue, plan.curve.kneeRelative, plan.curve.highlightPeakNits,
                              plan.curve.areaPeakNits, built.mapWidth, built.mapHeight, built.block),
                       category: .swPlayback)
        return built
    }

    // MARK: - Accounting

    private func complete(_ work: EncodedGPUWork, output: CVPixelBuffer, status: SDRToHDRStatus,
                          holdMs: Double) -> CVPixelBuffer? {
        processLock.lock()
        defer { processLock.unlock() }
        do {
            _ = try work.finish()
        } catch {
            if !isDisabled { recordFailure(error) }
            return nil
        }
        if !isDisabled { recordSuccess(holdMs, status: status) }
        return output
    }

    private func recordSuccess(_ ms: Double, status: SDRToHDRStatus) {
        consecutiveFailures = 0
        totalMs += ms
        recentMs.append(ms)
        if recentMs.count > Self.budgetWindow { recentMs.removeFirst() }
        stateLock.lock()
        _stats.framesProcessed += 1
        _stats.meanMs = totalMs / Double(_stats.framesProcessed)
        _stats.maxMs = max(_stats.maxMs, ms)
        let frames = _stats.framesProcessed
        let changed = _delivered != status
        if changed { _delivered = status }
        let handler = _onEvent
        stateLock.unlock()
        if changed { handler?(.processed(status)) }

        let windowMean = recentMs.reduce(0, +) / Double(recentMs.count)
        if frames % Self.budgetWindow == 0, timingLinesLogged < Self.timingLines {
            timingLinesLogged += 1
            EngineLog.emit(String(format: "[SDRToHDR] timing: %.2f ms mean over %d frames at %.1f ms interval",
                                  windowMean, recentMs.count, frameInterval * 1000), category: .swPlayback)
        }
        let budgetMs = Self.budgetFraction * frameInterval * 1000
        if recentMs.count == Self.budgetWindow, windowMean > budgetMs {
            disable(reason: String(format: "over budget, %.2f ms mean over %d frames against %.2f ms",
                                   windowMean, Self.budgetWindow, budgetMs))
        }
    }

    private func recordFailure(_ error: Error) {
        if EncodedGPUWork.isBackgroundRefusal(error) {
            if !backgroundRefusalNoted {
                backgroundRefusalNoted = true
                EngineLog.emit("[SDRToHDR] GPU work not permitted in the background, passing frames through",
                               category: .swPlayback)
            }
            return
        }
        consecutiveFailures += 1
        stateLock.lock()
        _stats.failures += 1
        stateLock.unlock()
        if consecutiveFailures >= Self.maxConsecutiveFailures {
            disable(reason: "\(consecutiveFailures) consecutive failures, last: \(error)")
        }
    }

    private func notePassThrough(_ note: String) {
        guard note != lastPassThroughNote else { return }
        lastPassThroughNote = note
        EngineLog.emit("[SDRToHDR] passing frames through: \(note)", category: .swPlayback)
    }

    private func disable(reason: String) {
        guard !isDisabled else { return }
        isDisabled = true
        resources = nil
        stateLock.lock()
        _disabledReason = reason
        let stats = _stats
        let handler = _onEvent
        stateLock.unlock()
        EngineLog.emit(String(format: "[SDRToHDR] disabled: %@ (frames %d, failures %d, mean %.2f ms, max %.2f ms)",
                              reason, stats.framesProcessed, stats.failures, stats.meanMs, stats.maxMs),
                       category: .swPlayback)
        handler?(.disabled(reason: reason, stats: stats))
    }
}

struct SDRToHDRStageError: GPUStageFailure, CustomStringConvertible {
    let description: String
    let underlying: Error?
    init(_ description: String, underlying: Error? = nil) {
        self.description = description
        self.underlying = underlying
    }
}

/// Layout matches `SDRToHDRParams` in `SDRToHDRShaderSource`: 4-byte scalars only, so Swift and Metal
/// agree on every offset.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
struct SDRToHDRKernelParams {
    var originX: UInt32, originY: UInt32
    var width: UInt32, height: UInt32
    var mapWidth: UInt32, mapHeight: UInt32
    var block: UInt32, frameIndex: UInt32
    var hlg: UInt32, tenBitInput: UInt32
    var codeScale: Float, yOffset: Float, yRange: Float, cOffset: Float, cRange: Float
    var kr: Float, kb: Float
    var m00: Float, m01: Float, m02: Float
    var m10: Float, m11: Float, m12: Float
    var m20: Float, m21: Float, m22: Float
    var referenceWhite: Float, knee: Float, kneePQ: Float, whitePQ: Float
    var highlightPeak: Float, areaPeak: Float, saturation: Float
    var debandThreshold: Float, frameInterval: Float
    /// 0 sends the picture as SDR inside the HDR signal, 1 fully expanded (a fade passes between).
    var amount: Float

    /// About 120 blocks across: 8 px below 1280 wide, 16 to 2560, 32 above.
    static func block(forWidth width: Int) -> Int {
        width <= 1280 ? 8 : (width <= 2560 ? 16 : 32)
    }

    init(plan: SDRToHDRPlan, picture: FrameUpscaler.PictureRegion, mapWidth: Int, mapHeight: Int, block: Int,
         frameIndex: UInt32, tenBit: Bool, videoRange: Bool, matrix: UpscaleMatrix, primaries: SDRToHDRPrimaries,
         frameInterval: Double, amount: Float = 1) {
        originX = UInt32(picture.x); originY = UInt32(picture.y)
        width = UInt32(picture.width); height = UInt32(picture.height)
        self.mapWidth = UInt32(mapWidth); self.mapHeight = UInt32(mapHeight)
        self.block = UInt32(block); self.frameIndex = frameIndex
        hlg = plan.signal == .hlg ? 1 : 0
        tenBitInput = tenBit ? 1 : 0
        // Only the code range and the matrix are read here; this stage's shader sites chroma itself.
        let color = FrameChainColorParams(tenBit: tenBit, videoRange: videoRange, matrix: matrix, siting: .left,
                                          origin: (0, 0))
        codeScale = color.codeScale; yOffset = color.yOffset; yRange = color.yRange
        cOffset = color.cOffset; cRange = color.cRange; kr = color.kr; kb = color.kb
        let m = primaries.toBT2020.map { Float($0) }
        m00 = m[0]; m01 = m[1]; m02 = m[2]
        m10 = m[3]; m11 = m[4]; m12 = m[5]
        m20 = m[6]; m21 = m[7]; m22 = m[8]
        let white = plan.curve.referenceWhiteNits
        referenceWhite = Float(white)
        knee = Float(plan.curve.kneeRelative)
        kneePQ = Float(SDRToHDRCurve.pq(nits: plan.curve.kneeRelative * white))
        whitePQ = Float(SDRToHDRCurve.pq(nits: white))
        highlightPeak = Float(plan.curve.highlightPeakNits)
        areaPeak = Float(plan.curve.areaPeakNits)
        saturation = Float(plan.curve.highlightSaturation)
        // In Y' (0...1) units: just under two 8-bit codes, one 10-bit code and a half.
        debandThreshold = tenBit ? 1.5 / 876 : 1.8 / 219
        self.frameInterval = Float(frameInterval)
        self.amount = min(max(amount, 0), 1)
    }
}

/// Layout matches `SDRToHDRState` in the shader.
struct SDRToHDRKernelState {
    var logMean: Float
    var apl: Float
    var initialized: UInt32
    var pad: Float
}

@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class SDRToHDRKernels: @unchecked Sendable {
    static let statsThreads = 256
    let lumaMap: MTLComputePipelineState
    let frameStats: MTLComputePipelineState
    let convert: MTLComputePipelineState

    private static let cache = MetalPipelineCache<SDRToHDRKernels>()

    private init(lumaMap: MTLComputePipelineState, frameStats: MTLComputePipelineState,
                 convert: MTLComputePipelineState) {
        self.lumaMap = lumaMap
        self.frameStats = frameStats
        self.convert = convert
    }

    static func shared(for device: MTLDevice) throws -> SDRToHDRKernels {
        try cache.resolve(device: device) {
            let library = try device.makeLibrary(source: SDRToHDRShaderSource.source, options: nil)
            func pipeline(_ name: String) throws -> MTLComputePipelineState {
                guard let function = library.makeFunction(name: name) else {
                    throw SDRToHDRStageError("kernel \(name) missing")
                }
                return try device.makeComputePipelineState(function: function)
            }
            let stats = try pipeline("sdrToHDRFrameStats")
            guard stats.maxTotalThreadsPerThreadgroup >= statsThreads else {
                throw SDRToHDRStageError("frame stats kernel takes \(stats.maxTotalThreadsPerThreadgroup) threads")
            }
            return SDRToHDRKernels(lumaMap: try pipeline("sdrToHDRLumaMap"), frameStats: stats,
                                   convert: try pipeline("sdrToHDRConvert"))
        }
    }
}

enum SDRToHDRShaderSource {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct SDRToHDRParams {
        uint originX; uint originY;
        uint width; uint height;
        uint mapWidth; uint mapHeight;
        uint block; uint frameIndex;
        uint hlg; uint tenBitInput;
        float codeScale; float yOffset; float yRange; float cOffset; float cRange;
        float kr; float kb;
        float m00; float m01; float m02;
        float m10; float m11; float m12;
        float m20; float m21; float m22;
        float referenceWhite; float knee; float kneePQ; float whitePQ;
        float highlightPeak; float areaPeak; float saturation;
        float debandThreshold; float frameInterval;
        float amount;
    };

    struct SDRToHDRState { float logMean; float apl; uint initialized; float pad; };

    constant float3 kLum2020 = float3(0.2627, 0.6780, 0.0593);

    inline float sdrDecodeY(float v, constant SDRToHDRParams &p) { return (v * p.codeScale - p.yOffset) / p.yRange; }
    inline float2 sdrDecodeC(float2 v, constant SDRToHDRParams &p) { return (v * p.codeScale - p.cOffset) / p.cRange; }

    inline float3 sdrToRGB(float y, float2 c, constant SDRToHDRParams &p) {
        float kg = 1.0 - p.kr - p.kb;
        float r = y + 2.0 * (1.0 - p.kr) * c.y;
        float b = y + 2.0 * (1.0 - p.kb) * c.x;
        float g = (y - p.kr * r - p.kb * b) / kg;
        return saturate(float3(r, g, b));
    }

    // BT.1886 with a zero black level.
    inline float sdrEOTF(float v) { return powr(saturate(v), 2.4); }

    inline float pqEncode(float nits) {
        float y = powr(clamp(nits, 0.0, 10000.0) / 10000.0, 0.1593017578125);
        return powr((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
    }

    inline float pqDecode(float e) {
        float ep = powr(saturate(e), 1.0 / 78.84375);
        return 10000.0 * powr(max(ep - 0.8359375, 0.0) / (18.8515625 - 18.6875 * ep), 1.0 / 0.1593017578125);
    }

    inline float hlgOETF(float e) {
        const float a = 0.17883277; const float b = 0.28466892; const float c = 0.55991073;
        e = saturate(e);
        return e <= 1.0 / 12.0 ? sqrt(3.0 * e) : a * log(12.0 * e - b) + c;
    }

    inline uint sdrHash(uint x) {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return x;
    }

    inline float sdrRand(uint2 pos, uint frame, uint salt) {
        uint h = sdrHash(pos.x * 1973u + pos.y * 9277u + frame * 26699u + salt * 104729u);
        return float(h & 0xffffffu) / 16777216.0;
    }

    // SDRToHDRCurve.expand: identity in nit below the knee, a Hermite in PQ from the knee to `peak` above.
    inline float sdrExpand(float y, float peak, constant SDRToHDRParams &p) {
        if (y <= p.knee || peak <= p.referenceWhite) { return y * p.referenceWhite; }
        float uk = p.kneePQ;
        float h = p.whitePQ - uk;
        float t1 = pqEncode(peak);
        float d = (t1 - uk) / h;
        float s = saturate((pqEncode(min(y, 1.0) * p.referenceWhite) - uk) / h);
        float s2 = s * s; float s3 = s2 * s;
        float f = (2.0 * s3 - 3.0 * s2 + 1.0) * uk + (s3 - 2.0 * s2 + s) * h
                + (-2.0 * s3 + 3.0 * s2) * t1 + (s3 - s2) * h * 2.0 * d;
        return pqDecode(f);
    }

    kernel void sdrToHDRLumaMap(constant SDRToHDRParams &p [[buffer(0)]],
                                texture2d<float, access::read> yTex [[texture(0)]],
                                texture2d<float, access::write> map [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= p.mapWidth || gid.y >= p.mapHeight) { return; }
        uint x0 = gid.x * p.block; uint y0 = gid.y * p.block;
        uint x1 = min(x0 + p.block, p.width); uint y1 = min(y0 + p.block, p.height);
        float sum = 0.0; float peak = 0.0; float n = 0.0;
        for (uint y = y0; y < y1; y += 2u) {
            for (uint x = x0; x < x1; x += 2u) {
                float l = sdrEOTF(sdrDecodeY(yTex.read(uint2(x + p.originX, y + p.originY)).r, p));
                sum += l; peak = max(peak, l); n += 1.0;
            }
        }
        map.write(float4(n > 0.0 ? sum / n : 0.0, peak, 0.0, 1.0), gid);
    }

    kernel void sdrToHDRFrameStats(constant SDRToHDRParams &p [[buffer(0)]],
                                   device SDRToHDRState &state [[buffer(1)]],
                                   texture2d<float, access::read> map [[texture(0)]],
                                   uint tid [[thread_index_in_threadgroup]]) {
        threadgroup float logSum[256];
        threadgroup float linSum[256];
        float ls = 0.0; float ms = 0.0;
        uint count = p.mapWidth * p.mapHeight;
        for (uint i = tid; i < count; i += 256u) {
            float m = map.read(uint2(i % p.mapWidth, i / p.mapWidth)).r;
            ls += log2(m + 0.001);
            ms += m;
        }
        logSum[tid] = ls; linSum[tid] = ms;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) { logSum[tid] += logSum[tid + s]; linSum[tid] += linSum[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            float n = float(max(count, 1u));
            float key = logSum[0] / n;
            float apl = linSum[0] / n;
            // A jump of more than 1.25 stops in the log-average is a scene cut: no fade across it.
            if (state.initialized == 0u || abs(key - state.logMean) > 1.25) {
                state.logMean = key; state.apl = apl; state.initialized = 1u;
            } else {
                float a = 1.0 - exp(-max(p.frameInterval, 0.001) / 0.5);
                state.logMean = mix(state.logMean, key, a);
                state.apl = mix(state.apl, apl, a);
            }
        }
    }

    kernel void sdrToHDRConvert(constant SDRToHDRParams &p [[buffer(0)]],
                                const device SDRToHDRState &state [[buffer(1)]],
                                texture2d<float, access::read> yTex [[texture(0)]],
                                texture2d<float, access::sample> cTex [[texture(1)]],
                                texture2d<float, access::read> map [[texture(2)]],
                                texture2d<float, access::write> oy [[texture(3)]],
                                texture2d<float, access::write> oc [[texture(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= p.width / 2u || gid.y >= p.height / 2u) { return; }
        constexpr sampler bilinear(coord::pixel, address::clamp_to_edge, filter::linear);
        int2 lo = int2(p.originX, p.originY);
        int2 hi = lo + int2(p.width - 1u, p.height - 1u);
        float3 r0 = float3(p.m00, p.m01, p.m02);
        float3 r1 = float3(p.m10, p.m11, p.m12);
        float3 r2 = float3(p.m20, p.m21, p.m22);
        // A bright frame holds large areas closer to SDR white, so the picture does not get tiring.
        float bright = smoothstep(0.22, 0.5, state.apl);
        float areaPeak = mix(p.areaPeak, max(p.referenceWhite * 1.25, p.areaPeak * 0.7), bright);
        float invBlock = 1.0 / float(p.block);
        float2 mapMax = float2(float(p.mapWidth) - 1.0, float(p.mapHeight) - 1.0);
        float3 encodedSum = float3(0.0);

        for (uint k = 0u; k < 4u; k++) {
            uint2 pix = gid * 2u + uint2(k & 1u, k >> 1u);
            int2 src = int2(pix) + lo;
            float y = sdrDecodeY(yTex.read(uint2(src)).r, p);
            float2 c = sdrDecodeC(cTex.sample(bilinear, (float2(src) + 0.5) * 0.5).rg, p);

            // Deband: where four taps on a ring all sit within the threshold, the five-sample mean
            // replaces the pixel, which turns 8-bit steps into a ramp before they are stretched.
            float radius = 8.0 + 7.0 * sdrRand(pix, 0u, 1u);
            float angle = 6.2831853 * sdrRand(pix, 0u, 2u);
            float2 dir = float2(cos(angle), sin(angle)) * radius;
            float2 taps[4] = { dir, -dir, float2(-dir.y, dir.x), float2(dir.y, -dir.x) };
            float ySum = 0.0; float2 cSum = float2(0.0); bool flat = true;
            for (uint t = 0u; t < 4u; t++) {
                int2 q = clamp(src + int2(rint(taps[t])), lo, hi);
                float yt = sdrDecodeY(yTex.read(uint2(q)).r, p);
                float2 ct = sdrDecodeC(cTex.sample(bilinear, (float2(q) + 0.5) * 0.5).rg, p);
                flat = flat && abs(yt - y) < p.debandThreshold && all(abs(ct - c) < float2(p.debandThreshold));
                ySum += yt; cSum += ct;
            }
            if (flat) { y = mix(y, (y + ySum) * 0.2, p.amount); c = mix(c, (c + cSum) * 0.2, p.amount); }

            float3 lin = powr(sdrToRGB(y, c, p), float3(2.4));
            float3 w = max(float3(dot(r0, lin), dot(r1, lin), dot(r2, lin)), float3(0.0));
            float lum = dot(w, kLum2020);

            // Neighbourhood brightness: the four nearest map blocks, weighted by distance and by how
            // close their brightness is to this pixel's (joint bilateral), so an edge does not glow.
            float2 mp = (float2(pix) + 0.5) * invBlock - 0.5;
            float2 base = floor(mp);
            float2 f = mp - base;
            float logLum = log2(lum + 0.001);
            float acc = 0.0; float wsum = 0.0; float plain = 0.0;
            for (uint t = 0u; t < 4u; t++) {
                float2 o = float2(float(t & 1u), float(t >> 1u));
                float2 tc = clamp(base + o, float2(0.0), mapMax);
                float mv = map.read(uint2(tc)).r;
                float wb = (o.x > 0.5 ? f.x : 1.0 - f.x) * (o.y > 0.5 ? f.y : 1.0 - f.y);
                float d = log2(mv + 0.001) - logLum;
                float wr = exp(-d * d * 1.4);
                acc += wb * wr * mv; wsum += wb * wr; plain += wb * mv;
            }
            float local = wsum > 0.0001 ? acc / wsum : plain;
            // A pixel well above its neighbourhood is a highlight and may go to the full peak.
            float specular = smoothstep(1.15, 2.2, lum / max(local, 0.001));
            float peak = mix(areaPeak, p.highlightPeak, specular);

            float outNits = mix(lum * p.referenceWhite, sdrExpand(lum, peak, p), p.amount);
            float gain = outNits / max(lum * p.referenceWhite, 0.000001);
            float3 n = w * (p.referenceWhite * gain);

            // A little chroma back in expanded highlights, none on skin hues (about 123 degrees in CbCr).
            float hw = smoothstep(p.knee, 1.0, lum);
            float hue = atan2(c.y, c.x);
            float dh = abs(hue - 2.147);
            dh = min(dh, 6.2831853 - dh);
            float skin = exp(-(dh * dh) / 0.245);
            float sat = 1.0 + p.saturation * hw * (1.0 - skin) * p.amount;
            float L = dot(n, kLum2020);
            n = max(L + (n - L) * sat, float3(0.0));

            // Past the peak: toward the pixel's own luminance, keeping hue, rather than a clip.
            float mx = max(n.r, max(n.g, n.b));
            if (mx > peak) {
                if (L < peak) { n = L + (n - L) * ((peak - L) / max(mx - L, 0.000001)); }
                else { n *= peak / mx; }
            }

            float3 e;
            if (p.hlg != 0u) {
                // BT.2100 inverse OOTF for a 1000 nit display (system gamma 1.2), then the HLG OETF.
                float yd = max(dot(n, kLum2020) / 1000.0, 0.000001);
                float3 s = (n / 1000.0) * powr(yd, (1.0 / 1.2) - 1.0);
                e = float3(hlgOETF(s.r), hlgOETF(s.g), hlgOETF(s.b));
            } else {
                e = float3(pqEncode(n.r), pqEncode(n.g), pqEncode(n.b));
            }
            float ye = dot(e, kLum2020);
            float dither = sdrRand(pix, p.frameIndex, 3u) + sdrRand(pix, p.frameIndex, 4u) - 1.0;
            float code = clamp(rint(64.0 + 876.0 * ye + dither), 0.0, 1023.0);
            oy.write(float4(code * 64.0 / 65535.0), pix);
            encodedSum += e;
        }

        float3 e = encodedSum * 0.25;
        float ye = dot(e, kLum2020);
        float2 cc = float2((e.b - ye) / 1.8814, (e.r - ye) / 1.4746);
        float2 dither = float2(sdrRand(gid, p.frameIndex, 5u) + sdrRand(gid, p.frameIndex, 6u) - 1.0,
                               sdrRand(gid, p.frameIndex, 7u) + sdrRand(gid, p.frameIndex, 8u) - 1.0);
        float2 codes = clamp(rint(float2(512.0) + 896.0 * cc + dither), float2(0.0), float2(1023.0));
        oc.write(float4(codes * 64.0 / 65535.0, 0.0, 0.0), gid);
    }
    """
}
#endif
