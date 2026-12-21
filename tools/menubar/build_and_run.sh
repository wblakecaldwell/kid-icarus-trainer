#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_DIR/.." && pwd)"
APP_DIR="$REPO_DIR/runs/KidIcarusTrainer.app"
PAUSE_FILE="$REPO_DIR/runs/.pause"

mkdir -p "$APP_DIR/Contents/MacOS"

echo "Compiling KidIcarusMenuBar.swift..."
swiftc -O \
  -framework Cocoa \
  -framework CoreGraphics \
  "$SCRIPT_DIR/KidIcarusMenuBar.swift" \
  -o "$APP_DIR/Contents/MacOS/KidIcarusTrainer"

cat > "$APP_DIR/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>KidIcarusTrainer</string>
  <key>CFBundleDisplayName</key>
  <string>Kid Icarus Trainer</string>
  <key>CFBundleIdentifier</key>
  <string>com.kidicarus.trainer.menubar</string>
  <key>CFBundleVersion</key>
  <string>1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleExecutable</key>
  <string>KidIcarusTrainer</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSUIElement</key>
  <true/>
  <key>KidIcarusPauseFile</key>
  <string>${PAUSE_FILE}</string>
  <key>KidIcarusProjectRoot</key>
  <string>${PROJECT_ROOT}</string>
</dict>
</plist>
EOF

echo "Built: $APP_DIR"
if [[ "${1:-}" != "--build-only" ]]; then
  pkill -x KidIcarusTrainer 2>/dev/null || true
  open "$APP_DIR"
  echo "Launched KidIcarusTrainer in the macOS menu bar."
fi
