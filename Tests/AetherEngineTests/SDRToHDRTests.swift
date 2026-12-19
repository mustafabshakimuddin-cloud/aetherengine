import Foundation
import Testing
@testable import AetherEngine

/// Reel fork: the pure half of SDR to HDR. The curve keeps SDR below the knee, rises monotonically to the
/// peak, and the route is taken only for SDR on a display that takes the signal.
@Suite("SDR to HDR (Reel fork)")
struct SDRToHDRTests {

    private static let hdrTV = DisplayCapabilities(supportsHDR: true, supportsDolbyVision: true,
                                                   supportsHDR10: true, supportsHLG: true)
    private static let hlgOnly = DisplayCapabilities(supportsHDR: true, supportsDolbyVision: false,
                                                     supportsHDR10: false, supportsHLG: true)
    private static let sdrTV = DisplayCapabilities(supportsHDR: false, supportsDolbyVision: false,
                                                   supportsHDR10: false, supportsHLG: false)

    private static func decide(
        options: SDRToHDROptions? = SDRToHDROptions(), isDolbyVision: Bool = false, isSDR: Bool = true,
        upscale: Bool = false, caps: DisplayCapabilities = hdrTV, fourTwoZero: Bool = true,
        airPlay: Bool = false
    ) -> SDRToHDRRouteDecision {
        SDRToHDRRouteDecision.decide(
            options: options, osSupportsStage: true, isDolbyVision: isDolbyVision, isSDR: isSDR,
            upscaleRequested: upscale, capabilities: caps, isFourTwoZero: fourTwoZero, width: 1920, height: 1080,
            wirelessAirPlayRoute: airPlay, demuxedAudioLive: false)
    }

    @Test func curveKeepsSDRBelowTheKneeAndReachesThePeak() {
        for strength in SDRToHDRStrength.allCases {
            let curve = SDRToHDRCurve(strength: strength, displayPeakNits: 1000, signal: .hdr10)
            let white = curve.referenceWhiteNits
            #expect(abs(curve.nits(relative: curve.kneeRelative * 0.9, peakNits: curve.highlightPeakNits)
                        - curve.kneeRelative * 0.9 * white) < 0.01)
            #expect(abs(curve.nits(relative: 1, peakNits: curve.highlightPeakNits) - curve.highlightPeakNits) < 1)
            var last = 0.0
            for step in 0...200 {
                let value = curve.nits(relative: Double(step) / 200, peakNits: curve.highlightPeakNits)
                #expect(value >= last - 1e-9)
                last = value
            }
            #expect(curve.areaPeakNits <= curve.highlightPeakNits)
        }
    }

    @Test func peaksFollowTheDisplayAndHLGCapsAtItsReference() {
        let strong = SDRToHDRCurve(strength: .strong, displayPeakNits: 1600, signal: .hdr10)
        #expect(strong.highlightPeakNits == 1600)
        let hlg = SDRToHDRCurve(strength: .strong, displayPeakNits: 1600, signal: .hlg)
        #expect(hlg.highlightPeakNits == 1000)
        let dim = SDRToHDRCurve(strength: .standard, displayPeakNits: 100, signal: .hdr10)
        #expect(dim.highlightPeakNits == 2 * SDRToHDRCurve.defaultReferenceWhiteNits)
        // An EDR screen: SDR white at 100 nit and a peak of eight times that, which standard reaches.
        let edr = SDRToHDRCurve(strength: .standard, displayPeakNits: 800, signal: .hdr10, referenceWhiteNits: 100)
        #expect(edr.highlightPeakNits == 800 && edr.areaPeakNits == 200)
        #expect(SDRToHDRCurve(strength: .subtle, displayPeakNits: 800, signal: .hdr10,
                              referenceWhiteNits: 100).highlightPeakNits == 295)
        #expect(SDRToHDRCurve(strength: .strong, displayPeakNits: 800, signal: .hdr10,
                              referenceWhiteNits: 100).highlightPeakNits == 800)
        #expect(abs(edr.nits(relative: 0.3, peakNits: edr.highlightPeakNits) - 30) < 0.01)
    }

    @Test func pqRoundTrips() {
        for nits in [0.1, 1.0, 100, 203, 1000, 4000] {
            #expect(abs(SDRToHDRCurve.nits(pq: SDRToHDRCurve.pq(nits: nits)) - nits) / nits < 1e-6)
        }
    }

    @Test func primariesKeepWhite() {
        for primaries in [SDRToHDRPrimaries.bt709, .ebu3213, .smpteC] {
            let m = primaries.toBT2020
            for row in 0..<3 {
                #expect(abs(m[row * 3] + m[row * 3 + 1] + m[row * 3 + 2] - 1) < 1e-6)
            }
        }
        // BT.709 red in BT.2020, per BT.2087.
        let m = SDRToHDRPrimaries.bt709.toBT2020
        #expect(abs(m[0] - 0.6274) < 0.001 && abs(m[1] - 0.3293) < 0.001 && abs(m[2] - 0.0433) < 0.001)
    }

    @Test func routeTakesOnlySDROnAnHDRDisplay() {
        #expect(Self.decide().plan?.signal == .hdr10)
        #expect(Self.decide(caps: Self.hlgOnly).plan?.signal == .hlg)
        #expect(Self.decide(options: SDRToHDROptions(output: .hdr10), caps: Self.hlgOnly)
                == .notTaken(.displayNoHDR))
        #expect(Self.decide(options: nil) == .notTaken(.preferenceOff))
        #expect(Self.decide(isDolbyVision: true) == .notTaken(.dolbyVision))
        #expect(Self.decide(isSDR: false) == .notTaken(.notSDR))
        #expect(Self.decide(upscale: true) == .notTaken(.upscaleRequested))
        #expect(Self.decide(caps: Self.sdrTV) == .notTaken(.displayNoHDR))
        #expect(Self.decide(fourTwoZero: false) == .notTaken(.notFourTwoZero))
        #expect(Self.decide(airPlay: true) == .notTaken(.wirelessAirPlayRoute))
        #expect(Self.decide().confirmed(panelTakesHDR: false) == .notTaken(.panelStayedSDR))
        #expect(Self.decide().plan?.videoFormat == .hdr10)
    }

    @Test func hostNoteSaysWhyItDidNotRun() {
        #expect(Self.decide().hostNote == nil)
        #expect(Self.decide(options: nil).hostNote == nil)
        #expect(Self.decide(caps: Self.sdrTV).hostNote == SDRToHDRRouteDecision.Reason.displayNoHDR.text)
    }

    @Test func optionsStartEnabledAndStatusCarriesTheSwitch() {
        #expect(SDRToHDROptions().enabled)
        guard let plan = Self.decide(options: SDRToHDROptions(enabled: false)).plan else {
            Issue.record("an option that starts off still takes the route"); return
        }
        #expect(!SDRToHDRStatus(plan: plan, enabled: false).enabled)
    }

    @Test func rebuildKeepsTheDisable() {
        guard let plan = Self.decide().plan else { Issue.record("no plan"); return }
        let disabled = SDRToHDRStatus(plan: plan, disabledReason: "over budget")
        #expect(SDRToHDRRouteDecision.forRebuild(sessionPlan: plan, optionOn: true, disabled: nil).plan == plan)
        #expect(SDRToHDRRouteDecision.forRebuild(sessionPlan: plan, optionOn: true, disabled: disabled).plan == nil)
        #expect(SDRToHDRRouteDecision.forRebuild(sessionPlan: plan, optionOn: false, disabled: nil).plan == nil)
    }

    @Test func customSourceRefusesTurningItOn() {
        var on = LoadOptions()
        on.sdrToHDR = SDRToHDROptions()
        let off = LoadOptions()
        #expect(SessionOptionCorrection.sdrToHDRRouteRefusal(isCustomSource: true, current: off, proposed: on)
                == .sdrToHDRRouteNeedsFreshLoad)
        #expect(SessionOptionCorrection.sdrToHDRRouteRefusal(isCustomSource: true, current: on, proposed: off) == nil)
        #expect(SessionOptionCorrection.sdrToHDRRouteRefusal(isCustomSource: false, current: off, proposed: on) == nil)
    }
}
