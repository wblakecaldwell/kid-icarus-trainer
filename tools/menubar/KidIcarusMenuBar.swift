import Cocoa
import CoreGraphics
import Darwin

enum TrainerVisualState: Equatable {
    case idle
    case running
    case paused
}

struct ActiveProcess {
    let pid: Int32
    let pgid: Int32
    let isOvernightLoop: Bool
    let isTrainGym: Bool
}

struct TrainingPreset {
    let title: String
    let args: [String]
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    private let projectRootURL: URL
    private let pauseFileURL: URL
    private let idleThresholdSeconds: TimeInterval

    private let defaults = UserDefaults.standard
    private let autoResumeKey = "KidIcarusAutoResumeEnabled"
    private let autoPauseKey = "KidIcarusAutoPauseOnActivityEnabled"

    private var autoResumeEnabled = true
    private var autoPauseOnActivityEnabled = true
    private var lastEventNote: String?

    // Process tracking
    private let processQueue = DispatchQueue(label: "com.kidicarus.trainer.proc", qos: .utility)
    private var activeProcesses: [ActiveProcess] = []
    private var isCheckingProcesses = false
    private var lastProcessPoll: Date = .distantPast

    // Activity tracking ("multiple movements within 10 seconds")
    private let activityWindowSeconds: TimeInterval = 10.0
    private let minMovementGapSeconds: TimeInterval = 0.8
    private let requiredMovementsToPause = 2
    private let manualActionGraceSeconds: TimeInterval = 15.0
    private var recentMovements: [Date] = []
    private var lastObservedIdle: TimeInterval = 9999.0
    private var lastMousePos: NSPoint = NSEvent.mouseLocation
    private var activityGraceUntil: Date = .distantPast

    // UI elements
    private var statusItem: NSStatusItem!
    private var statusMenuItem: NSMenuItem!
    private var idleMenuItem: NSMenuItem!
    private var startMenuItem: NSMenuItem!
    private var presetsMenuItem: NSMenuItem!
    private var togglePauseMenuItem: NSMenuItem!
    private var stopMenuItem: NSMenuItem!
    private var autoPauseMenuItem: NSMenuItem!
    private var autoResumeMenuItem: NSMenuItem!
    private var openLogMenuItem: NSMenuItem!
    private var pollTimer: Timer?

    private lazy var runningIcon: NSImage = makePitIcon(state: .running)
    private lazy var pausedIcon: NSImage = makePitIcon(state: .paused)
    private lazy var idleIcon: NSImage = makePitIcon(state: .idle)

    private let presets: [TrainingPreset] = [
        TrainingPreset(title: "Continuous — High Director / Run (30m)", args: ["--continuous", "--runs", "1", "--minutes", "30"]),
        TrainingPreset(title: "Continuous — High Director / Run (45m)", args: ["--continuous", "--runs", "1", "--minutes", "45"]),
        TrainingPreset(title: "Continuous — High Director / 4 Runs (30m)", args: ["--continuous", "--runs", "4", "--minutes", "30"]),
        TrainingPreset(title: "Single Run Only (1 × 30m, No Director)", args: ["--waves", "1", "--runs", "1", "--minutes", "30", "--no-commit"]),
    ]

    init(projectRootURL: URL, pauseFileURL: URL, idleMinutes: Double) {
        self.projectRootURL = projectRootURL
        self.pauseFileURL = pauseFileURL
        self.idleThresholdSeconds = max(1.0, idleMinutes * 60.0)
        super.init()

        if defaults.object(forKey: autoResumeKey) != nil {
            self.autoResumeEnabled = defaults.bool(forKey: autoResumeKey)
        }
        if defaults.object(forKey: autoPauseKey) != nil {
            self.autoPauseOnActivityEnabled = defaults.bool(forKey: autoPauseKey)
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)

        let menu = NSMenu()
        menu.autoenablesItems = false

        statusMenuItem = NSMenuItem(title: "Kid Icarus: Checking...", action: nil, keyEquivalent: "")
        statusMenuItem.isEnabled = false
        menu.addItem(statusMenuItem)

        idleMenuItem = NSMenuItem(title: "Idle: 0s", action: nil, keyEquivalent: "")
        idleMenuItem.isEnabled = false
        menu.addItem(idleMenuItem)

        menu.addItem(.separator())

        startMenuItem = NSMenuItem(title: "Start Continuous Training (High Director / Run)", action: #selector(startDefaultSweep), keyEquivalent: "s")
        startMenuItem.target = self
        menu.addItem(startMenuItem)

        presetsMenuItem = NSMenuItem(title: "Start Preset", action: nil, keyEquivalent: "")
        let presetsSubmenu = NSMenu()
        presetsSubmenu.autoenablesItems = false
        for (idx, preset) in presets.enumerated() {
            let item = NSMenuItem(title: preset.title, action: #selector(startPreset(_:)), keyEquivalent: "")
            item.target = self
            item.tag = idx
            presetsSubmenu.addItem(item)
        }
        presetsMenuItem.submenu = presetsSubmenu
        menu.addItem(presetsMenuItem)

        togglePauseMenuItem = NSMenuItem(title: "Pause Training", action: #selector(togglePause), keyEquivalent: "p")
        togglePauseMenuItem.target = self
        menu.addItem(togglePauseMenuItem)

        stopMenuItem = NSMenuItem(title: "Stop Training", action: #selector(stopTraining), keyEquivalent: "x")
        stopMenuItem.target = self
        menu.addItem(stopMenuItem)

        menu.addItem(.separator())

        autoPauseMenuItem = NSMenuItem(
            title: "Auto-Pause on Activity (2+ moves / 10s)",
            action: #selector(toggleAutoPause),
            keyEquivalent: "u"
        )
        autoPauseMenuItem.target = self
        autoPauseMenuItem.state = autoPauseOnActivityEnabled ? .on : .off
        menu.addItem(autoPauseMenuItem)

        let minsLabel = Int(round(idleThresholdSeconds / 60.0))
        autoResumeMenuItem = NSMenuItem(
            title: "Auto-Play After \(minsLabel)m Idle",
            action: #selector(toggleAutoResume),
            keyEquivalent: "a"
        )
        autoResumeMenuItem.target = self
        autoResumeMenuItem.state = autoResumeEnabled ? .on : .off
        menu.addItem(autoResumeMenuItem)

        menu.addItem(.separator())

        openLogMenuItem = NSMenuItem(title: "Open Training Log", action: #selector(openLatestLog), keyEquivalent: "l")
        openLogMenuItem.target = self
        menu.addItem(openLogMenuItem)

        let quitItem = NSMenuItem(title: "Quit Tray App", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu

        lastObservedIdle = systemIdleSeconds()
        lastMousePos = NSEvent.mouseLocation
        pollActiveProcessesAsync(force: true)
        refreshState()

        pollTimer = Timer.scheduledTimer(
            timeInterval: 0.5,
            target: self,
            selector: #selector(onTimerTick),
            userInfo: nil,
            repeats: true
        )
    }

    // MARK: - State Helpers

    private var isPauseSentinelSet: Bool {
        FileManager.default.fileExists(atPath: pauseFileURL.path)
    }

    private var hasActiveTraining: Bool {
        !activeProcesses.isEmpty
    }

    private var visualState: TrainerVisualState {
        if !hasActiveTraining {
            return .idle
        }
        return isPauseSentinelSet ? .paused : .running
    }

    private var launcherLogURL: URL {
        projectRootURL
            .appendingPathComponent("repo/runs/overnight/tray_launcher.log")
    }

    private func systemIdleSeconds() -> TimeInterval {
        let anyInput = CGEventType(rawValue: UInt32.max)!
        return CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: anyInput)
    }

    private func shortTimeString(_ date: Date = Date()) -> String {
        let fmt = DateFormatter()
        fmt.dateFormat = "HH:mm"
        return fmt.string(from: date)
    }

    // MARK: - Process Polling

    private func pollActiveProcessesAsync(force: Bool = false) {
        let now = Date()
        if !force && now.timeIntervalSince(lastProcessPoll) < 2.0 {
            return
        }
        if isCheckingProcesses {
            return
        }
        isCheckingProcesses = true
        lastProcessPoll = now

        processQueue.async { [weak self] in
            let procs = Self.scanTrainingProcesses()
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.activeProcesses = procs
                self.isCheckingProcesses = false
                self.refreshState()
            }
        }
    }

    private static func scanTrainingProcesses() -> [ActiveProcess] {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/ps")
        proc.arguments = ["-eo", "pid=,pgid=,command="]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
        } catch {
            return []
        }

        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()

        guard let output = String(data: data, encoding: .utf8) else { return [] }
        let myPid = ProcessInfo.processInfo.processIdentifier
        var results: [ActiveProcess] = []

        for rawLine in output.split(separator: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty else { continue }

            // Parse "<pid> <pgid> <command...>"
            let parts = line.split(maxSplits: 2, omittingEmptySubsequences: true, whereSeparator: { $0 == " " || $0 == "\t" })
            guard parts.count == 3,
                  let pid = Int32(parts[0]),
                  let pgid = Int32(parts[1]) else { continue }
            if pid == myPid { continue }

            let cmd = String(parts[2])
            if cmd.contains("pause_training.py") || cmd.contains("KidIcarusTrainer") {
                continue
            }
            let isLoop = cmd.contains("experiments/continuous_train.py") || cmd.contains("experiments/overnight_loop.py")
            let isTrain = cmd.contains("experiments.train_gym.train")
            if isLoop || isTrain {
                results.append(ActiveProcess(pid: pid, pgid: pgid, isOvernightLoop: isLoop, isTrainGym: isTrain))
            }
        }
        return results
    }

    // MARK: - Training Control Actions

    @objc private func startDefaultSweep() {
        launchContinuousTrain(args: ["--continuous", "--runs", "1", "--minutes", "30"], label: "Continuous (High Director / 30m run)")
    }

    @objc private func startPreset(_ sender: NSMenuItem) {
        let idx = sender.tag
        guard idx >= 0 && idx < presets.count else { return }
        let preset = presets[idx]
        launchContinuousTrain(args: preset.args, label: preset.title)
    }

    private func launchContinuousTrain(args: [String], label: String) {
        if hasActiveTraining {
            return
        }

        // Clear any leftover pause sentinel before starting
        if isPauseSentinelSet {
            try? FileManager.default.removeItem(at: pauseFileURL)
        }

        let venvPython = projectRootURL.appendingPathComponent("repo/venv/bin/python").path
        let loopScript = projectRootURL.appendingPathComponent("repo/experiments/continuous_train.py").path
        let logURL = launcherLogURL
        let fm = FileManager.default

        guard fm.isExecutableFile(atPath: venvPython), fm.fileExists(atPath: loopScript) else {
            lastEventNote = "Missing venv or continuous_train.py"
            refreshState()
            return
        }

        try? fm.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: nil)
        }

        let header = "\n=== Tray App Launch (\(label)) at \(ISO8601DateFormatter().string(from: Date())) ===\n"
        if let fh = try? FileHandle(forWritingTo: logURL) {
            fh.seekToEndOfFile()
            if let data = header.data(using: .utf8) {
                fh.write(data)
            }
            try? fh.close()
        }

        guard let outHandle = try? FileHandle(forWritingTo: logURL) else {
            lastEventNote = "Could not open launcher log"
            refreshState()
            return
        }
        outHandle.seekToEndOfFile()

        // Fork into a detached session (start_new_session=True) so continuous_train.py is
        // reparented to launchd (survives closing Antigravity or quitting this tray app)
        // and owns its own process group so Stop Training can cleanly terminate the whole tree.
        let bootstrap = "import subprocess, sys; subprocess.Popen(sys.argv[1:], start_new_session=True)"
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: venvPython)
        proc.arguments = ["-c", bootstrap, venvPython, loopScript] + args
        proc.currentDirectoryURL = projectRootURL
        proc.standardOutput = outHandle
        proc.standardError = outHandle
        proc.standardInput = FileHandle.nullDevice

        var env = ProcessInfo.processInfo.environment
        let home = NSHomeDirectory()
        env["HOME"] = home
        env["PATH"] = "\(home)/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        env["PYTHONUNBUFFERED"] = "1"
        env["KID_ICARUS_PAUSE_FILE"] = pauseFileURL.path
        proc.environment = env

        do {
            try proc.run()
            activityGraceUntil = Date().addingTimeInterval(manualActionGraceSeconds)
            recentMovements.removeAll()
            lastEventNote = "Started at \(shortTimeString())"
            pollActiveProcessesAsync(force: true)
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { [weak self] in
                self?.pollActiveProcessesAsync(force: true)
            }
        } catch {
            lastEventNote = "Failed to start"
        }
        try? outHandle.close()
        refreshState()
    }

    @objc private func stopTraining() {
        let procs = activeProcesses
        if procs.isEmpty {
            return
        }

        // Remove pause sentinel so any paused train.py exits cleanly on SIGTERM
        if isPauseSentinelSet {
            try? FileManager.default.removeItem(at: pauseFileURL)
        }

        let myPgid = getpgrp()
        var signaledPgid = Set<Int32>()

        // Prefer signaling process groups of continuous_train.py (when detached) so child agy/caffeinate/train also stop.
        for p in procs {
            if p.pgid > 1 && p.pgid != myPgid && (p.pid == p.pgid || p.isOvernightLoop) {
                if !signaledPgid.contains(p.pgid) {
                    Darwin.kill(-p.pgid, SIGTERM)
                    signaledPgid.insert(p.pgid)
                }
            }
            Darwin.kill(p.pid, SIGTERM)
        }

        recentMovements.removeAll()
        lastEventNote = "Stopped at \(shortTimeString())"
        pollActiveProcessesAsync(force: true)
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            self?.pollActiveProcessesAsync(force: true)
        }
        refreshState()
    }

    private func setPaused(_ pause: Bool, reason: String? = nil) {
        let fm = FileManager.default
        if pause {
            let dir = pauseFileURL.deletingLastPathComponent()
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let iso = ISO8601DateFormatter().string(from: Date())
            let body = "paused_at=\(iso)\nsource=menubar\n"
            try? body.write(to: pauseFileURL, atomically: true, encoding: .utf8)
            if let reason = reason {
                lastEventNote = "\(reason) at \(shortTimeString())"
            } else {
                lastEventNote = nil
            }
        } else {
            if fm.fileExists(atPath: pauseFileURL.path) {
                try? fm.removeItem(at: pauseFileURL)
            }
            if let reason = reason {
                lastEventNote = "\(reason) at \(shortTimeString())"
            } else {
                lastEventNote = nil
                // Manual resume: grant grace period so moving mouse off the menu doesn't re-pause
                activityGraceUntil = Date().addingTimeInterval(manualActionGraceSeconds)
            }
            recentMovements.removeAll()
        }
        refreshState()
    }

    @objc private func togglePause() {
        if !hasActiveTraining {
            if isPauseSentinelSet {
                setPaused(false)
            }
            return
        }
        setPaused(!isPauseSentinelSet)
    }

    @objc private func toggleAutoPause() {
        autoPauseOnActivityEnabled.toggle()
        defaults.set(autoPauseOnActivityEnabled, forKey: autoPauseKey)
        autoPauseMenuItem.state = autoPauseOnActivityEnabled ? .on : .off
        recentMovements.removeAll()
        if autoPauseOnActivityEnabled {
            activityGraceUntil = Date().addingTimeInterval(manualActionGraceSeconds)
        }
        refreshState()
    }

    @objc private func toggleAutoResume() {
        autoResumeEnabled.toggle()
        defaults.set(autoResumeEnabled, forKey: autoResumeKey)
        autoResumeMenuItem.state = autoResumeEnabled ? .on : .off
        refreshState()
    }

    @objc private func openLatestLog() {
        let overnightDir = projectRootURL.appendingPathComponent("repo/runs/overnight")
        var targetURL: URL? = nil
        if FileManager.default.fileExists(atPath: launcherLogURL.path) {
            targetURL = launcherLogURL
        } else if FileManager.default.fileExists(atPath: overnightDir.path) {
            targetURL = overnightDir
        }
        if let url = targetURL {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func quitApp() {
        NSApplication.shared.terminate(nil)
    }

    // MARK: - Timer & Activity Detection

    @objc private func onTimerTick() {
        let now = Date()
        let idle = systemIdleSeconds()
        let mousePos = NSEvent.mouseLocation

        // 1. Poll running training processes every 2s
        pollActiveProcessesAsync(force: false)

        // 2. Detect user activity (multiple distinct movements/inputs within 10s)
        let mouseDelta = hypot(mousePos.x - lastMousePos.x, mousePos.y - lastMousePos.y)
        let freshInputDetected = (idle + 0.05 < lastObservedIdle) || (mouseDelta >= 12.0)
        lastObservedIdle = idle
        lastMousePos = mousePos

        // Prune movements older than 10 seconds
        recentMovements.removeAll { now.timeIntervalSince($0) > activityWindowSeconds }

        if freshInputDetected {
            let canCountNewMovement: Bool
            if let last = recentMovements.last {
                canCountNewMovement = now.timeIntervalSince(last) >= minMovementGapSeconds
            } else {
                canCountNewMovement = true
            }
            if canCountNewMovement {
                recentMovements.append(now)
            }
        }

        // 3. Auto-Pause on Activity (only when actively training & past manual grace window)
        if autoPauseOnActivityEnabled &&
            hasActiveTraining &&
            !isPauseSentinelSet &&
            now >= activityGraceUntil &&
            recentMovements.count >= requiredMovementsToPause {
            recentMovements.removeAll()
            setPaused(true, reason: "Auto-paused")
            return
        }

        // 4. Auto-Play after idle threshold (only when training is active & paused)
        if autoResumeEnabled &&
            hasActiveTraining &&
            isPauseSentinelSet &&
            idle >= idleThresholdSeconds {
            setPaused(false, reason: "Auto-played")
            return
        }

        refreshState(idleSeconds: idle)
    }

    // MARK: - UI Refresh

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
        let state = visualState
        let idle = idleSeconds ?? systemIdleSeconds()
        let active = hasActiveTraining
        let paused = isPauseSentinelSet

        if let button = statusItem.button {
            switch state {
            case .running:
                button.image = runningIcon
                button.toolTip = "Kid Icarus: TRAINING (click for controls)"
            case .paused:
                button.image = pausedIcon
                button.toolTip = "Kid Icarus: PAUSED (click to resume)"
            case .idle:
                button.image = idleIcon
                button.toolTip = "Kid Icarus: IDLE — Not Training (click to start)"
            }
            button.imagePosition = .imageOnly
            button.title = ""
        }

        switch state {
        case .idle:
            if let note = lastEventNote {
                statusMenuItem.title = "Kid Icarus: IDLE (\(note))"
            } else {
                statusMenuItem.title = "Kid Icarus: IDLE (Not Running)"
            }
        case .paused:
            var ageText = ""
            if let attrs = try? FileManager.default.attributesOfItem(atPath: pauseFileURL.path),
               let mdate = attrs[.modificationDate] as? Date {
                ageText = " (\(formatDuration(Date().timeIntervalSince(mdate))))"
            }
            if let note = lastEventNote {
                statusMenuItem.title = "Kid Icarus: PAUSED\(ageText) — \(note)"
            } else {
                statusMenuItem.title = "Kid Icarus: PAUSED\(ageText)"
            }
        case .running:
            let kind = activeProcesses.contains(where: { $0.isTrainGym }) ? "PPO" : "Sweep"
            if let note = lastEventNote {
                statusMenuItem.title = "Kid Icarus: TRAINING [\(kind)] (\(note))"
            } else {
                statusMenuItem.title = "Kid Icarus: TRAINING [\(kind)]"
            }
        }

        startMenuItem.isEnabled = !active
        presetsMenuItem.isEnabled = !active
        if let submenu = presetsMenuItem.submenu {
            for item in submenu.items {
                item.isEnabled = !active
            }
        }

        if active {
            togglePauseMenuItem.isEnabled = true
            togglePauseMenuItem.title = paused ? "Play (Resume Training)" : "Pause Training"
            stopMenuItem.isEnabled = true
        } else {
            togglePauseMenuItem.isEnabled = paused
            togglePauseMenuItem.title = paused ? "Clear Pause Sentinel" : "Pause Training"
            stopMenuItem.isEnabled = false
        }

        autoPauseMenuItem.state = autoPauseOnActivityEnabled ? .on : .off
        autoResumeMenuItem.state = autoResumeEnabled ? .on : .off

        let minsLabel = Int(round(idleThresholdSeconds / 60.0))
        if autoResumeEnabled && state == .paused {
            let remaining = max(0, idleThresholdSeconds - idle)
            idleMenuItem.title = "Idle: \(formatDuration(idle)) (auto-play in \(formatDuration(remaining)))"
        } else if autoPauseOnActivityEnabled && state == .running {
            let now = Date()
            if now < activityGraceUntil {
                let graceRem = Int(ceil(activityGraceUntil.timeIntervalSince(now)))
                idleMenuItem.title = "Idle: \(formatDuration(idle)) (auto-pause armed in \(graceRem)s)"
            } else {
                idleMenuItem.title = "Idle: \(formatDuration(idle)) (auto-pause: armed)"
            }
        } else {
            idleMenuItem.title = "Idle: \(formatDuration(idle)) (auto-play: \(autoResumeEnabled ? "\(minsLabel)m" : "off"))"
        }
    }

    // MARK: - 8-bit Pit Icon Renderer

    /// Renders a crisp 18x18pt (36x36px Retina) 8-bit Pit avatar with a live status badge.
    private func makePitIcon(state: TrainerVisualState) -> NSImage {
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

        let alpha: CGFloat
        switch state {
        case .running: alpha = 1.0
        case .paused:  alpha = 0.58
        case .idle:    alpha = 0.42
        }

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
        let img = NSImage(size: ptSize, flipped: true) { _ in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            ctx.interpolationQuality = .none
            ctx.setShouldAntialias(false)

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

            // Crisp antialiased status badge in bottom-right corner
            ctx.setShouldAntialias(true)
            let badgeRect = CGRect(x: 9.5, y: 9.5, width: 8.0, height: 8.0)
            let badgeColor: NSColor
            switch state {
            case .running:
                badgeColor = NSColor(srgbRed: 0.16, green: 0.80, blue: 0.26, alpha: 1.0)
            case .paused:
                badgeColor = NSColor(srgbRed: 1.00, green: 0.58, blue: 0.00, alpha: 1.0)
            case .idle:
                badgeColor = NSColor(srgbRed: 0.52, green: 0.54, blue: 0.58, alpha: 1.0)
            }

            NSColor(srgbRed: 0.08, green: 0.08, blue: 0.08, alpha: 0.85).setFill()
            ctx.fillEllipse(in: badgeRect.insetBy(dx: -0.6, dy: -0.6))

            badgeColor.setFill()
            ctx.fillEllipse(in: badgeRect)

            NSColor.white.setFill()
            switch state {
            case .running:
                let tri = CGMutablePath()
                tri.move(to: CGPoint(x: 12.2, y: 11.3))
                tri.addLine(to: CGPoint(x: 15.6, y: 13.5))
                tri.addLine(to: CGPoint(x: 12.2, y: 15.7))
                tri.closeSubpath()
                ctx.addPath(tri)
                ctx.fillPath()
            case .paused:
                ctx.fill(CGRect(x: 11.7, y: 11.4, width: 1.3, height: 4.2))
                ctx.fill(CGRect(x: 14.0, y: 11.4, width: 1.3, height: 4.2))
            case .idle:
                ctx.fill(CGRect(x: 11.8, y: 11.8, width: 3.4, height: 3.4))
            }
            return true
        }
        img.isTemplate = false
        return img
    }
}

func parseArgs() -> (URL, URL, Double) {
    let args = CommandLine.arguments
    var pausePath = ProcessInfo.processInfo.environment["KID_ICARUS_PAUSE_FILE"]
    var projectRootPath = ProcessInfo.processInfo.environment["KID_ICARUS_PROJECT_ROOT"]
    var idleMinutes = 15.0

    var i = 1
    while i < args.count {
        if args[i] == "--pause-file", i + 1 < args.count {
            pausePath = args[i + 1]
            i += 2
        } else if args[i] == "--project-root", i + 1 < args.count {
            projectRootPath = args[i + 1]
            i += 2
        } else if args[i] == "--idle-minutes", i + 1 < args.count, let v = Double(args[i + 1]) {
            idleMinutes = v
            i += 2
        } else {
            i += 1
        }
    }

    let resolvedPause: URL
    if let p = pausePath, !p.isEmpty {
        resolvedPause = URL(fileURLWithPath: p)
    } else if let bundled = Bundle.main.object(forInfoDictionaryKey: "KidIcarusPauseFile") as? String, !bundled.isEmpty {
        resolvedPause = URL(fileURLWithPath: bundled)
    } else {
        resolvedPause = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("repo/runs/.pause")
    }

    let resolvedRoot: URL
    if let r = projectRootPath, !r.isEmpty {
        resolvedRoot = URL(fileURLWithPath: r)
    } else if let bundled = Bundle.main.object(forInfoDictionaryKey: "KidIcarusProjectRoot") as? String, !bundled.isEmpty {
        resolvedRoot = URL(fileURLWithPath: bundled)
    } else {
        // Infer project root from <root>/repo/runs/.pause
        resolvedRoot = resolvedPause
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    return (resolvedRoot, resolvedPause, idleMinutes)
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let (projectRootURL, pauseURL, idleMins) = parseArgs()
let delegate = AppDelegate(projectRootURL: projectRootURL, pauseFileURL: pauseURL, idleMinutes: idleMins)
app.delegate = delegate
app.run()
