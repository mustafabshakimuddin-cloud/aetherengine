import CoreVideo
import Foundation

// Reel fork: SDR to HDR conversion ("fake HDR"). An SDR title is mapped, frame by frame on the GPU, into an
// HDR10 (PQ) or HLG signal for the display it plays on. Mid-tones keep the SDR look (diffuse white at
// BT.2408's 203 nit); only highlights above a knee are expanded, small bright details further than large
// bright areas. The pure parts live here: the public options and status, the curve and the route decision.

/// The HDR signal `LoadOptions.sdrToHDR` sends.
public enum SDRToHDROutputFormat: String, Sendable, Equatable, Hashable, CaseIterable {
    /// HDR10 when the display takes it, else HLG. Dolby Vision cannot be made from SDR during playback
    /// (it needs per-scene metadata from a grade), and every Dolby Vision display also takes HDR10.
    case automatic
    /// HDR10 (PQ). Not taken when the display does not report HDR10.
    case hdr10
    /// HLG. Not taken when the display does not report HLG.
    case hlg
}

/// How far `LoadOptions.sdrToHDR` expands highlights.
public enum SDRToHDRStrength: String, Sendable, Equatable, Hashable, CaseIterable {
    /// Highlights up to three times SDR white, large bright areas up to 1.5 times.
    case subtle
    /// Highlights up to the display's peak (at most ten times SDR white), large bright areas up to twice.
    case standard
    /// Highlights up to the display's peak, large bright areas up to 2.6 times SDR white.
    case strong
}

/// SDR to HDR conversion for an SDR title (Reel fork, `LoadOptions.sdrToHDR`).
public struct SDRToHDROptions: Sendable, Equatable, Hashable {
    /// The signal to send. `.automatic` picks HDR10, else HLG.
    public var output: SDRToHDROutputFormat
    public var strength: SDRToHDRStrength
    /// The display's peak in nit, from twice SDR white to 4000. tvOS does not report a TV's peak, so the
    /// host passes a typical 1000 there and the TV fits the rest; on a Mac, iPhone or iPad, the peak of
    /// the screen the picture is on (its potential EDR headroom times `referenceWhiteNits`). An HLG
    /// signal is mapped for a 1000 nit reference display whatever this says.
    public var displayPeakNits: Double
    /// Where SDR white lands, in nit. 203 (BT.2408) for a TV in HDR mode. Apple's EDR displays show
    /// 100 nit of PQ at SDR white (EDR 1.0), so a Mac, iPhone or iPad passes 100 to keep the picture's
    /// mid-tones exactly as bright as the SDR original.
    public var referenceWhiteNits: Double
    /// Whether the conversion starts on. Off still takes the route (software path, HDR signal), with the
    /// picture sent exactly as SDR inside it, so `AetherEngine.setSDRToHDREnabled(_:)` can switch it on
    /// and off on the playing picture without a reload.
    public var enabled: Bool

    public init(output: SDRToHDROutputFormat = .automatic, strength: SDRToHDRStrength = .standard,
                displayPeakNits: Double = 1000, referenceWhiteNits: Double = 203, enabled: Bool = true) {
        self.output = output
        self.strength = strength
        self.displayPeakNits = displayPeakNits
        self.referenceWhiteNits = referenceWhiteNits
        self.enabled = enabled
    }
}

/// The HDR signal an SDR to HDR session sends.
public enum SDRToHDRSignal: String, Sendable, Equatable, Hashable {
    case hdr10, hlg
}

/// What the SDR to HDR conversion is doing for the current session, published as
/// `AetherEngine.activeSDRToHDR` once the first converted frame is delivered, nil otherwise.
public struct SDRToHDRStatus: Sendable, Equatable {
    public let signal: SDRToHDRSignal
    public let strength: SDRToHDRStrength
    /// Where SDR's diffuse white lands (BT.2408).
    public let referenceWhiteNits: Double
    /// The peak a small highlight is expanded to.
    public let highlightPeakNits: Double
    /// The peak a large bright area is held to.
    public let areaPeakNits: Double
    /// Set when the conversion switched itself off mid-session (repeated failures or a sustained overrun
    /// of the frame budget); frames are then delivered as SDR.
    public let disabledReason: String?
    /// Whether the expansion is switched on (`setSDRToHDREnabled(_:)`); off sends the picture as SDR.
    public let enabled: Bool

    init(plan: SDRToHDRPlan, disabledReason: String? = nil, enabled: Bool = true) {
        self.enabled = enabled
        signal = plan.signal
        strength = plan.strength
        referenceWhiteNits = plan.curve.referenceWhiteNits
        highlightPeakNits = plan.curve.highlightPeakNits
        areaPeakNits = plan.curve.areaPeakNits
        self.disabledReason = disabledReason
    }
}

/// The highlight expansion. Below the knee the picture is SDR shown at 203 nit diffuse white (identity in
/// nit); above it a cubic Hermite in the PQ domain carries the knee to SDR white (relative 1.0) onto the
/// pixel's peak, slope-continuous at the knee and monotone (Fritsch-Carlson, alpha = 1/delta, beta = 2).
/// The shader runs the same curve with a per-pixel peak between `areaPeakNits` and `highlightPeakNits`.
struct SDRToHDRCurve: Equatable, Sendable {
    /// BT.2408's diffuse white, the default.
    static let defaultReferenceWhiteNits = 203.0
    /// A display peak below twice SDR white gives the curve no room; it is raised to that.
    static let minimumPeakOverWhite = 2.0
    static let maximumDisplayPeakNits = 4000.0
    /// `.standard` stops at ten times SDR white, however bright the display: the display's own peak on
    /// an EDR screen (SDR white at 100 nit), and about 1000 nit on a TV, which gets 1000 from tvOS anyway.
    static let standardPeakOverWhite = 10.0
    /// `.subtle` stops at three times SDR white.
    static let subtlePeakOverWhite = 2.95

    /// Where SDR white lands, in nit.
    var referenceWhiteNits: Double
    /// HLG is mapped for its reference display (BT.2100: 1000 nit, system gamma 1.2).
    static let hlgReferencePeakNits = 1000.0

    /// Relative linear SDR luminance where the expansion starts.
    var kneeRelative: Double
    /// The peak of a small highlight (a lamp, a reflection).
    var highlightPeakNits: Double
    /// The peak a large bright area (sky, a white wall) is held to.
    var areaPeakNits: Double
    /// Chroma added in fully expanded highlights (skin hues are left alone in the shader).
    var highlightSaturation: Double

    init(strength: SDRToHDRStrength, displayPeakNits: Double, signal: SDRToHDRSignal,
         referenceWhiteNits: Double = SDRToHDRCurve.defaultReferenceWhiteNits) {
        let white = min(max(referenceWhiteNits.isFinite ? referenceWhiteNits : Self.defaultReferenceWhiteNits, 80), 300)
        self.referenceWhiteNits = white
        var peak = min(max(displayPeakNits.isFinite ? displayPeakNits : 1000, Self.minimumPeakOverWhite * white),
                       Self.maximumDisplayPeakNits)
        if signal == .hlg { peak = min(peak, Self.hlgReferencePeakNits) }
        switch strength {
        case .subtle:
            kneeRelative = 0.60
            highlightPeakNits = min(Self.subtlePeakOverWhite * white, peak)
            areaPeakNits = 1.5 * white
            highlightSaturation = 0.03
        case .standard:
            kneeRelative = 0.50
            highlightPeakNits = min(Self.standardPeakOverWhite * white, peak)
            areaPeakNits = 2.0 * white
            highlightSaturation = 0.06
        case .strong:
            kneeRelative = 0.42
            highlightPeakNits = peak
            areaPeakNits = 2.6 * white
            highlightSaturation = 0.10
        }
        areaPeakNits = min(areaPeakNits, highlightPeakNits)
    }

    /// Output luminance in nit for relative linear SDR luminance `y` (1.0 = SDR white), to `peakNits`.
    func nits(relative y: Double, peakNits: Double) -> Double {
        Self.expand(relative: y, knee: kneeRelative, peakNits: peakNits, white: referenceWhiteNits)
    }

    static func expand(relative y: Double, knee: Double, peakNits: Double,
                       white: Double = defaultReferenceWhiteNits) -> Double {
        let y = min(max(y, 0), 1)
        guard y > knee, peakNits > white else { return y * white }
        let uk = pq(nits: knee * white), u1 = pq(nits: white), t1 = pq(nits: peakNits)
        let h = u1 - uk
        let delta = (t1 - uk) / h
        let m0 = 1.0, m1 = 2 * delta
        let s = (pq(nits: y * white) - uk) / h
        let s2 = s * s, s3 = s2 * s
        let f = (2 * s3 - 3 * s2 + 1) * uk + (s3 - 2 * s2 + s) * h * m0 + (-2 * s3 + 3 * s2) * t1 + (s3 - s2) * h * m1
        return nits(pq: f)
    }

    // SMPTE ST 2084.
    static let m1 = 2610.0 / 16384, m2 = 2523.0 / 4096 * 128
    static let c1 = 3424.0 / 4096, c2 = 2413.0 / 4096 * 32, c3 = 2392.0 / 4096 * 32

    static func pq(nits: Double) -> Double {
        let y = pow(max(nits, 0) / 10000, m1)
        return pow((c1 + c2 * y) / (1 + c3 * y), m2)
    }

    static func nits(pq e: Double) -> Double {
        let ep = pow(min(max(e, 0), 1), 1 / m2)
        return 10000 * pow(max(ep - c1, 0) / (c2 - c3 * ep), 1 / m1)
    }
}

/// Linear RGB of an SDR source's primaries to linear BT.2020, row-major. The source's colours stay
/// where they are inside the wider BT.2020 container: nothing is stretched into the wider gamut.
enum SDRToHDRPrimaries: Equatable, Sendable {
    case bt709, ebu3213, smpteC

    static func of(_ buffer: CVPixelBuffer) -> SDRToHDRPrimaries {
        guard let tag = CVBufferCopyAttachment(buffer, kCVImageBufferColorPrimariesKey, nil) as? String else {
            return .bt709
        }
        if tag == kCVImageBufferColorPrimaries_EBU_3213 as String { return .ebu3213 }
        if tag == kCVImageBufferColorPrimaries_SMPTE_C as String { return .smpteC }
        return .bt709
    }

    /// (x, y) of red, green, blue.
    var chromaticities: [(Double, Double)] {
        switch self {
        case .bt709: return [(0.640, 0.330), (0.300, 0.600), (0.150, 0.060)]
        case .ebu3213: return [(0.640, 0.330), (0.290, 0.600), (0.150, 0.060)]
        case .smpteC: return [(0.630, 0.340), (0.310, 0.595), (0.155, 0.070)]
        }
    }

    static let bt2020: [(Double, Double)] = [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]
    static let d65 = (0.3127, 0.3290)

    var toBT2020: [Double] {
        let src = Self.rgbToXYZ(chromaticities)
        let dst = Self.invert(Self.rgbToXYZ(Self.bt2020))
        return Self.multiply(dst, src)
    }

    static func rgbToXYZ(_ p: [(Double, Double)]) -> [Double] {
        func xyz(_ c: (Double, Double)) -> [Double] { [c.0 / c.1, 1, (1 - c.0 - c.1) / c.1] }
        let r = xyz(p[0]), g = xyz(p[1]), b = xyz(p[2])
        let m = [r[0], g[0], b[0], r[1], g[1], b[1], r[2], g[2], b[2]]
        let w = xyz(d65)
        let inv = invert(m)
        let s = [inv[0] * w[0] + inv[1] * w[1] + inv[2] * w[2],
                 inv[3] * w[0] + inv[4] * w[1] + inv[5] * w[2],
                 inv[6] * w[0] + inv[7] * w[1] + inv[8] * w[2]]
        return [m[0] * s[0], m[1] * s[1], m[2] * s[2],
                m[3] * s[0], m[4] * s[1], m[5] * s[2],
                m[6] * s[0], m[7] * s[1], m[8] * s[2]]
    }

    static func invert(_ m: [Double]) -> [Double] {
        let a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8]
        let A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
        let det = a * A + b * B + c * C
        return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
                B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
                C / det, -(a * h - b * g) / det, (a * e - b * d) / det]
    }

    static func multiply(_ x: [Double], _ y: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: 9)
        for r in 0..<3 { for c in 0..<3 { for k in 0..<3 { out[r * 3 + c] += x[r * 3 + k] * y[k * 3 + c] } } }
        return out
    }
}

/// What a load decided for SDR to HDR.
struct SDRToHDRPlan: Equatable, Sendable {
    var width: Int
    var height: Int
    var signal: SDRToHDRSignal
    var strength: SDRToHDRStrength
    var curve: SDRToHDRCurve

    /// The criteria format the panel is asked for.
    var videoFormat: VideoFormat { signal == .hdr10 ? .hdr10 : .hlg }
}

/// Whether a load takes the SDR to HDR route, and if not, why. Pure so every exit is unit-testable.
/// Decided twice: before the display criteria are written (so the panel is asked for HDR), and confirmed
/// once the panel has settled (`confirmed(panelTakesHDR:)`).
enum SDRToHDRRouteDecision: Equatable {
    case taken(SDRToHDRPlan)
    case notTaken(Reason)

    enum Reason: Equatable {
        case preferenceOff
        case unsupportedOS
        case dolbyVision
        case notSDR
        case upscaleRequested
        case displayNoHDR
        case notFourTwoZero
        case geometryUnknown
        case wirelessAirPlayRoute
        case demuxedAudioLive
        case panelStayedSDR
        case stageFailedEarlier
    }

    static func decide(
        options: SDRToHDROptions?, osSupportsStage: Bool, isDolbyVision: Bool, isSDR: Bool,
        upscaleRequested: Bool, capabilities: DisplayCapabilities, isFourTwoZero: Bool, width: Int, height: Int,
        wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool, stageFailedEarlier: (SDRToHDRPlan) -> Bool = { _ in false }
    ) -> SDRToHDRRouteDecision {
        guard let options else { return .notTaken(.preferenceOff) }
        guard osSupportsStage else { return .notTaken(.unsupportedOS) }
        guard !isDolbyVision else { return .notTaken(.dolbyVision) }
        guard isSDR else { return .notTaken(.notSDR) }
        guard !upscaleRequested else { return .notTaken(.upscaleRequested) }
        guard let signal = signal(for: options.output, capabilities: capabilities) else {
            return .notTaken(.displayNoHDR)
        }
        guard isFourTwoZero else { return .notTaken(.notFourTwoZero) }
        guard width > 0, height > 0 else { return .notTaken(.geometryUnknown) }
        guard !wirelessAirPlayRoute else { return .notTaken(.wirelessAirPlayRoute) }
        guard !demuxedAudioLive else { return .notTaken(.demuxedAudioLive) }
        let plan = SDRToHDRPlan(
            width: width, height: height, signal: signal, strength: options.strength,
            curve: SDRToHDRCurve(strength: options.strength, displayPeakNits: options.displayPeakNits, signal: signal,
                                 referenceWhiteNits: options.referenceWhiteNits))
        guard !stageFailedEarlier(plan) else { return .notTaken(.stageFailedEarlier) }
        return .taken(plan)
    }

    /// The signal for `output` on a display with `capabilities`, nil when it takes neither.
    static func signal(for output: SDRToHDROutputFormat, capabilities: DisplayCapabilities) -> SDRToHDRSignal? {
        switch output {
        case .automatic:
            if capabilities.supportsHDR10 { return .hdr10 }
            if capabilities.supportsHLG { return .hlg }
            return nil
        case .hdr10: return capabilities.supportsHDR10 ? .hdr10 : nil
        case .hlg: return capabilities.supportsHLG ? .hlg : nil
        }
    }

    /// The second step, once the panel settled: a panel left in SDR (Match Dynamic Range off on an
    /// Apple TV, or a Mac display with HDR off) would only tone map the converted picture back down.
    func confirmed(panelTakesHDR: Bool) -> SDRToHDRRouteDecision {
        guard case .taken = self else { return self }
        return panelTakesHDR ? self : .notTaken(.panelStayedSDR)
    }

    /// What a software host rebuilt in the session gets (seek recovery, track switch).
    static func forRebuild(
        sessionPlan: SDRToHDRPlan?, optionOn: Bool, disabled: SDRToHDRStatus?
    ) -> (plan: SDRToHDRPlan?, status: SDRToHDRStatus?) {
        guard optionOn, let sessionPlan else { return (nil, nil) }
        if let disabled { return (nil, disabled) }
        return (sessionPlan, nil)
    }

    var plan: SDRToHDRPlan? {
        if case let .taken(plan) = self { return plan }
        return nil
    }

    /// `AetherEngine.sdrToHDRRouteNote`: the reason it was not taken, nil when taken or not asked for.
    var hostNote: String? {
        if case let .notTaken(reason) = self, reason != .preferenceOff { return reason.text }
        return nil
    }

    var logLine: String? {
        switch self {
        case .notTaken(.preferenceOff):
            return nil
        case let .taken(plan):
            return String(format: "[SDRToHDR] taken: %dx%d to %@, %@, knee %.2f, highlights %g nit, areas %g nit",
                          plan.width, plan.height, plan.signal.rawValue, plan.strength.rawValue,
                          plan.curve.kneeRelative, plan.curve.highlightPeakNits, plan.curve.areaPeakNits)
        case let .notTaken(reason):
            return "[SDRToHDR] not taken (\(reason.text))"
        }
    }
}

extension SDRToHDRRouteDecision.Reason {
    var text: String {
        switch self {
        case .preferenceOff: return "sdrToHDR is off"
        case .unsupportedOS: return "needs OS 26"
        case .dolbyVision: return "Dolby Vision source"
        case .notSDR: return "source is already HDR"
        case .upscaleRequested: return "the low-resolution upscale is on"
        case .displayNoHDR: return "the display takes no HDR signal the option allows"
        case .notFourTwoZero: return "source is not 8 or 10-bit 4:2:0"
        case .geometryUnknown: return "source size unknown"
        case .wirelessAirPlayRoute: return "a wireless AirPlay receiver holds the audio route"
        case .demuxedAudioLive: return "live stream with demuxed audio"
        case .panelStayedSDR: return "the display stayed in SDR (Match Dynamic Range off, or HDR off)"
        case .stageFailedEarlier: return "the conversion disabled itself for this title earlier in this process"
        }
    }
}

/// Plans whose conversion disabled itself, remembered for the process so a reload of the same title
/// does not take the route again. Keyed with the frame rate (a slower title may keep up).
enum SDRToHDRFailureMemory {
    private struct Entry: Equatable {
        let plan: SDRToHDRPlan
        let frameRate: Double?
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var failed: [Entry] = []

    static func record(_ plan: SDRToHDRPlan, frameRate: Double?) {
        lock.lock(); defer { lock.unlock() }
        let entry = Entry(plan: plan, frameRate: frameRate)
        if !failed.contains(entry) { failed.append(entry) }
    }

    static func contains(_ plan: SDRToHDRPlan, frameRate: Double?) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return failed.contains { entry in
            guard entry.plan == plan else { return false }
            guard let rate = frameRate, let failedRate = entry.frameRate else { return true }
            return rate >= failedRate * 0.99
        }
    }

    static func removeAllForTesting() {
        lock.lock(); failed.removeAll(); lock.unlock()
    }
}
