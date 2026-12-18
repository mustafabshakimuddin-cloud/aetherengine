import Foundation
import AetherLibavformat
import AetherLibavutil

/// Reel fork: the load's side of the SDR to HDR conversion (`LoadOptions.sdrToHDR`). The decision reads the
/// probe and the display once per load; the published status follows the stage's own events.
extension AetherEngine {

    /// Whether the settled panel shows what the stage sends. On tvOS that takes Match Dynamic Range: with
    /// it off the TV stays in SDR and would only tone map the converted picture back down. macOS and iOS
    /// composite HDR per layer (EDR), so the route's own answer stands.
    nonisolated static func sdrToHDRPanelTakesHDR(routingPanelHDR: Bool, matchContentEnabled: Bool) -> Bool {
        #if os(tvOS)
        return routingPanelHDR && matchContentEnabled
        #else
        return routingPanelHDR
        #endif
    }

    func sdrToHDRRouteDecision(
        options: LoadOptions, videoStream: UnsafeMutablePointer<AVStream>?, dvProfile: Int?,
        capabilities: DisplayCapabilities, wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool
    ) -> SDRToHDRRouteDecision {
        guard options.sdrToHDR != nil else { return .notTaken(.preferenceOff) }

        var width = 0, height = 0
        var isSDR = false
        var isFourTwoZero = false
        var frameRate: Double?
        if let stream = videoStream, let cp = stream.pointee.codecpar {
            width = Int(cp.pointee.width)
            height = Int(cp.pointee.height)
            isSDR = UpscaleRouteDecision.isSDR(colorTransfer: cp.pointee.color_trc)
            isFourTwoZero = UpscaleRouteDecision.isEightBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
                || UpscaleRouteDecision.isTenBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
            frameRate = Self.detectFrameRate(stream: stream)
        }

        var osSupportsStage = false
        #if !targetEnvironment(simulator)
        if #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *) { osSupportsStage = true }
        #endif

        sourceSDRToHDRFrameRate = frameRate
        return SDRToHDRRouteDecision.decide(
            options: options.sdrToHDR, osSupportsStage: osSupportsStage, isDolbyVision: dvProfile != nil,
            isSDR: isSDR, upscaleRequested: options.upscalesLowResolutionVideo, capabilities: capabilities,
            isFourTwoZero: isFourTwoZero, width: width, height: height,
            wirelessAirPlayRoute: wirelessAirPlayRoute, demuxedAudioLive: demuxedAudioLive,
            stageFailedEarlier: { SDRToHDRFailureMemory.contains($0, frameRate: frameRate) })
    }

    /// Connects the stage `host`'s load built to `activeSDRToHDR`, catching up on what it did before the
    /// handler existed. A disable is latched for the session (`sourceSDRToHDRDisabled`), so no later host
    /// builds the stage again; frames then play as SDR on the same host, with no reload.
    func wireSDRToHDRStatus(from host: SoftwarePlaybackHost) {
        #if !targetEnvironment(simulator)
        guard #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *),
              let stage = host.frameInverseToneMapper as? FrameInverseToneMapper,
              let plan = host.sdrToHDRPlan else { return }
        stage.onEvent = { [weak self, weak host] event in
            Task { @MainActor in
                guard let self, let host, self.softwareHost === host else { return }
                switch event {
                case let .processed(status):
                    if self.sourceSDRToHDRDisabled == nil { self.activeSDRToHDR = status }
                case let .disabled(reason: reason, stats: _):
                    self.latchSDRToHDRDisabled(reason: reason, plan: plan)
                }
            }
        }
        if let delivered = stage.delivered, sourceSDRToHDRDisabled == nil {
            activeSDRToHDR = delivered
        }
        if let reason = stage.disabledReason {
            latchSDRToHDRDisabled(reason: reason, plan: plan)
        }
        #endif
    }

    private func latchSDRToHDRDisabled(reason: String, plan: SDRToHDRPlan) {
        guard sourceSDRToHDRDisabled == nil else { return }
        let status = SDRToHDRStatus(plan: plan, disabledReason: reason)
        activeSDRToHDR = status
        sourceSDRToHDRDisabled = status
        SDRToHDRFailureMemory.record(plan, frameRate: sourceSDRToHDRFrameRate)
    }
}
