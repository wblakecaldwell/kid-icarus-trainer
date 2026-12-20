import Cocoa
import CoreGraphics

final class AppDelegate: NSObject, NSApplicationDelegate {
    private let pauseFileURL: URL
    private let idleThresholdSeconds: TimeInterval
    private var autoResumeEnabled = true
    private var lastAutoResumeText: String?

    private var statusItem: NSStatusItem!
    private var statusMenuItem: NSMenuItem!
    private var idleMenuItem: NSMenuItem!
    private var toggleMenuItem: NSMenuItem!
    private var autoResumeMenuItem: NSMenuItem!
    private var pollTimer: Timer?

    private lazy var runningIcon: NSImage = makePitIcon(paused: false)
    private lazy var pausedIcon: NSImage = makePitIcon(paused: true)

    init(pauseFileURL: URL, idleMinutes: Double) {
        self.pauseFileURL = pauseFileURL
        self.idleThresholdSeconds = max(1.0, idleMinutes * 60.0)
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)

        let menu = NSMenu()

        statusMenuItem = NSMenuItem(title: "Kid Icarus: Checking...", action: nil, keyEquivalent: "")
        statusMenuItem.isEnabled = false
        menu.addItem(statusMenuItem)

        idleMenuItem = NSMenuItem(title: "Idle: 0s", action: nil, keyEquivalent: "")
        idleMenuItem.isEnabled = false
        menu.addItem(idleMenuItem)

        menu.addItem(.separator())

        toggleMenuItem = NSMenuItem(title: "Pause Training", action: #selector(togglePause), keyEquivalent: "p")
        toggleMenuItem.target = self
        menu.addItem(toggleMenuItem)

        let minsLabel = Int(round(idleThresholdSeconds / 60.0))
        autoResumeMenuItem = NSMenuItem(
            title: "Auto-Play After \(minsLabel)m Idle",
            action: #selector(toggleAutoResume),
            keyEquivalent: "a"
        )
        autoResumeMenuItem.target = self
        autoResumeMenuItem.state = .on
        menu.addItem(autoResumeMenuItem)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "Quit", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu

        refreshState()
        pollTimer = Timer.scheduledTimer(
            timeInterval: 2.0,
            target: self,
            selector: #selector(onTimerTick),
            userInfo: nil,
            repeats: true
        )
    }

    private var isPaused: Bool {
        FileManager.default.fileExists(atPath: pauseFileURL.path)
    }

    private func systemIdleSeconds() -> TimeInterval {
        // kCGAnyInputEventType (~0 / UInt32.max) tracks keyboard, mouse, and trackpad activity
        // without requiring Accessibility permissions.
        let anyInput = CGEventType(rawValue: UInt32.max)!
        return CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: anyInput)
    }

    private func setPaused(_ pause: Bool, reason: String? = nil) {
        let fm = FileManager.default
        if pause {
            let dir = pauseFileURL.deletingLastPathComponent()
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let iso = ISO8601DateFormatter().string(from: Date())
            let body = "paused_at=\(iso)\nsource=menubar\n"
            try? body.write(to: pauseFileURL, atomically: true, encoding: .utf8)
            lastAutoResumeText = nil
        } else {
            if fm.fileExists(atPath: pauseFileURL.path) {
                try? fm.removeItem(at: pauseFileURL)
            }
            if let reason = reason {
                let fmt = DateFormatter()
                fmt.dateFormat = "HH:mm"
                lastAutoResumeText = "\(reason) at \(fmt.string(from: Date()))"
            } else {
                lastAutoResumeText = nil
            }
        }
        refreshState()
    }

    @objc private func onTimerTick() {
        let idle = systemIdleSeconds()
        if isPaused && autoResumeEnabled && idle >= idleThresholdSeconds {
            setPaused(false, reason: "Auto-played")
            return
        }
        refreshState(idleSeconds: idle)
    }

    @objc private func togglePause() {
        setPaused(!isPaused)
    }

    @objc private func toggleAutoResume() {
        autoResumeEnabled.toggle()
        autoResumeMenuItem.state = autoResumeEnabled ? .on : .off
        refreshState()
    }

    @objc private func quitApp() {
        NSApplication.shared.terminate(nil)
    }

    private func formatDuration(_ seconds: TimeInterval) -> String {
        let s = max(0, Int(seconds))
        let m = s / 60
        let rem = s % 60
        if m > 0 {
            return "\(m)m \(rem)s"
        }
        return "\(rem)s"
    }

    private func refreshState(idleSeconds: TimeInterval? = nil) {
        let paused = isPaused
        let idle = idleSeconds ?? systemIdleSeconds()

        if let button = statusItem.button {
            button.image = paused ? pausedIcon : runningIcon
            button.imagePosition = .imageOnly
            button.title = ""
            button.toolTip = paused
                ? "Kid Icarus Training: PAUSED (click to play)"
                : "Kid Icarus Training: RUNNING (click to pause)"
        }

        if paused {
            var ageText = ""
            if let attrs = try? FileManager.default.attributesOfItem(atPath: pauseFileURL.path),
               let mdate = attrs[.modificationDate] as? Date {
                ageText = " (\(formatDuration(Date().timeIntervalSince(mdate))))"
            }
            statusMenuItem.title = "Kid Icarus: PAUSED\(ageText)"
            toggleMenuItem.title = "Play (Resume Training)"
        } else {
            if let note = lastAutoResumeText {
                statusMenuItem.title = "Kid Icarus: RUNNING (\(note))"
            } else {
                statusMenuItem.title = "Kid Icarus: RUNNING"
            }
            toggleMenuItem.title = "Pause Training"
        }

        let minsLabel = Int(round(idleThresholdSeconds / 60.0))
        if autoResumeEnabled && paused {
            let remaining = max(0, idleThresholdSeconds - idle)
            idleMenuItem.title = "Idle: \(formatDuration(idle)) (auto-play in \(formatDuration(remaining)))"
        } else {
            idleMenuItem.title = "Idle: \(formatDuration(idle)) (auto-play: \(autoResumeEnabled ? "\(minsLabel)m" : "off"))"
        }
    }

    /// Renders a crisp 18x18pt (36x36px Retina) 8-bit Pit avatar with a live play/pause badge.
    private func makePitIcon(paused: Bool) -> NSImage {
        let sprite: [String] = [
            ".....KKKKK......",
            "....KhHHHhK.....",
            "...KhHHHHHhK....",
            "..KHgLgLgLHK....",
            "..KHHLLLLHHK....",
            ".KKHSSSSSSHK....",
            ".KHSSSESESSK....",
            ".KHSSSESESSK....",
            ".KKSSSSSSSSK....",
            "LLK.KSSSSSK.....",
            "LLLK.KRRRK......",
            ".LLKKTTTTTK.....",
            "..KTTTTTTTK.....",
            "...KKKKKKK......",
            "................",
            "................",
        ]

        let alpha: CGFloat = paused ? 0.52 : 1.0
        let palette: [Character: NSColor] = [
            "K": NSColor(srgbRed: 0.10, green: 0.07, blue: 0.05, alpha: alpha),
            "H": NSColor(srgbRed: 0.56, green: 0.27, blue: 0.11, alpha: alpha),
            "h": NSColor(srgbRed: 0.78, green: 0.44, blue: 0.18, alpha: alpha),
            "L": NSColor(srgbRed: 0.98, green: 0.98, blue: 1.00, alpha: alpha),
            "g": NSColor(srgbRed: 0.26, green: 0.78, blue: 0.36, alpha: alpha),
            "S": NSColor(srgbRed: 1.00, green: 0.80, blue: 0.60, alpha: alpha),
            "E": NSColor(srgbRed: 0.08, green: 0.08, blue: 0.16, alpha: alpha),
            "R": NSColor(srgbRed: 0.90, green: 0.22, blue: 0.20, alpha: alpha),
            "T": NSColor(srgbRed: 0.96, green: 0.96, blue: 0.99, alpha: alpha),
        ]

        let ptSize = NSSize(width: 18, height: 18)
        let img = NSImage(size: ptSize, flipped: true) { rect in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            ctx.interpolationQuality = .none
            ctx.setShouldAntialias(false)

            // Draw 16x16 Pit sprite at 1pt per pixel, slightly upper-left so badge sits cleanly
            let px: CGFloat = 1.0
            let ox: CGFloat = 0.5
            let oy: CGFloat = 1.0
            for (rowIdx, row) in sprite.enumerated() {
                for (colIdx, ch) in row.enumerated() {
                    guard let color = palette[ch] else { continue }
                    color.setFill()
                    ctx.fill(CGRect(x: ox + CGFloat(colIdx) * px, y: oy + CGFloat(rowIdx) * px, width: px, height: px))
                }
            }

            // Draw crisp antialiased play/pause status badge in bottom-right corner
            ctx.setShouldAntialias(true)
            let badgeRect = CGRect(x: 9.5, y: 9.5, width: 8.0, height: 8.0)
            let badgeColor = paused
                ? NSColor(srgbRed: 1.00, green: 0.58, blue: 0.00, alpha: 1.0)
                : NSColor(srgbRed: 0.16, green: 0.80, blue: 0.26, alpha: 1.0)

            // Subtle dark ring so badge pops on both light and dark menu bars
            NSColor(srgbRed: 0.08, green: 0.08, blue: 0.08, alpha: 0.85).setFill()
            ctx.fillEllipse(in: badgeRect.insetBy(dx: -0.6, dy: -0.6))

            badgeColor.setFill()
            ctx.fillEllipse(in: badgeRect)

            NSColor.white.setFill()
            if paused {
                ctx.fill(CGRect(x: 11.7, y: 11.4, width: 1.3, height: 4.2))
                ctx.fill(CGRect(x: 14.0, y: 11.4, width: 1.3, height: 4.2))
            } else {
                let tri = CGMutablePath()
                tri.move(to: CGPoint(x: 12.2, y: 11.3))
                tri.addLine(to: CGPoint(x: 15.6, y: 13.5))
                tri.addLine(to: CGPoint(x: 12.2, y: 15.7))
                tri.closeSubpath()
                ctx.addPath(tri)
                ctx.fillPath()
            }
            return true
        }
        img.isTemplate = false
        return img
    }
}

func parseArgs() -> (URL, Double) {
    let args = CommandLine.arguments
    var pausePath = ProcessInfo.processInfo.environment["KID_ICARUS_PAUSE_FILE"]
    var idleMinutes = 15.0

    var i = 1
    while i < args.count {
        if args[i] == "--pause-file", i + 1 < args.count {
            pausePath = args[i + 1]
            i += 2
        } else if args[i] == "--idle-minutes", i + 1 < args.count, let v = Double(args[i + 1]) {
            idleMinutes = v
            i += 2
        } else {
            i += 1
        }
    }

    let resolved: URL
    if let p = pausePath, !p.isEmpty {
        resolved = URL(fileURLWithPath: p)
    } else if let bundled = Bundle.main.object(forInfoDictionaryKey: "KidIcarusPauseFile") as? String, !bundled.isEmpty {
        resolved = URL(fileURLWithPath: bundled)
    } else {
        resolved = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("repo/runs/.pause")
    }
    return (resolved, idleMinutes)
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let (pauseURL, idleMins) = parseArgs()
let delegate = AppDelegate(pauseFileURL: pauseURL, idleMinutes: idleMins)
app.delegate = delegate
app.run()
