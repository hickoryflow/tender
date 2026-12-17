// Package wslsetup prepares Windows and a WSL distribution to keep a Tender
// node running: it merges the settings a node needs into %UserProfile%\.wslconfig
// and /etc/wsl.conf, and adds a Windows task that starts the distribution when
// the user signs in. It reaches Windows through WSL interop. internal/doctor
// reads the same files and tasks through the helpers in this file, so its WSL
// checks agree with what Prepare writes.
package wslsetup

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
	"unicode/utf16"
)

// driveC is where WSL mounts the Windows C: drive. Tests point it at a fake.
var driveC = "/mnt/c"

// Command runs a Windows program through interop and returns its output.
// sudo resets PATH, so a program not on PATH is run from System32. It runs
// from the C: drive, since Windows refuses a Linux working directory.
func Command(name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	path, err := exec.LookPath(name)
	if err != nil {
		path = filepath.Join(driveC, "Windows", "System32", name)
	}
	cmd := exec.CommandContext(ctx, path, args...)
	if fi, err := os.Stat(driveC); err == nil && fi.IsDir() {
		cmd.Dir = driveC
	}
	out, err := cmd.Output()
	var ee *exec.ExitError
	if errors.As(err, &ee) && len(ee.Stderr) > 0 {
		err = fmt.Errorf("%s: %s", name, strings.TrimSpace(string(ee.Stderr)))
	}
	return string(out), err
}

// ProfileDir is the Linux path of the Windows user's %UserProfile%, or else
// the folder of the only .wslconfig under C:\Users, or "" when neither works.
func ProfileDir() string {
	if profile, err := Command("cmd.exe", "/c", "echo %USERPROFILE%"); err == nil {
		profile = strings.TrimSpace(profile)
		if out, err := execOutput("wslpath", "-u", profile); err == nil && !strings.Contains(profile, "%") {
			return strings.TrimSpace(out)
		}
	}
	if found, _ := filepath.Glob(filepath.Join(driveC, "Users", "*", ".wslconfig")); len(found) == 1 {
		return filepath.Dir(found[0])
	}
	return ""
}

// WSLConfigPath is the Linux path of %UserProfile%\.wslconfig, or "" when the
// profile was not found.
func WSLConfigPath() string {
	if dir := ProfileDir(); dir != "" {
		return filepath.Join(dir, ".wslconfig")
	}
	return ""
}

// Distro is this WSL distribution's name. sudo drops $WSL_DISTRO_NAME, so it
// falls back to the name in this distribution's Windows path,
// \\wsl.localhost\<name>\.
func Distro() string {
	if d := os.Getenv("WSL_DISTRO_NAME"); d != "" {
		return d
	}
	out, err := execOutput("wslpath", "-w", "/")
	if err != nil {
		return ""
	}
	parts := strings.Split(strings.Trim(strings.TrimSpace(out), `\`), `\`)
	if len(parts) < 2 {
		return ""
	}
	return parts[1]
}

// ReadConfig parses a WSL config file, .wslconfig or wsl.conf, into
// "section.key" values with lowercase names. A missing or unreadable file
// gives an empty map.
func ReadConfig(path string) map[string]string {
	settings := map[string]string{}
	text, _, err := readText(path)
	if path == "" || err != nil {
		return settings
	}
	section := ""
	sc := bufio.NewScanner(strings.NewReader(text))
	for sc.Scan() {
		line := trimLine(sc.Text())
		switch {
		case line == "" || line[0] == '#' || line[0] == ';':
		case line[0] == '[':
			section = sectionName(line)
		default:
			k, v, _ := strings.Cut(line, "=")
			settings[section+"."+strings.ToLower(strings.TrimSpace(k))] = value(v)
		}
	}
	return settings
}

func execOutput(name string, args ...string) (string, error) {
	out, err := exec.Command(name, args...).Output()
	return string(out), err
}

func trimLine(line string) string { return strings.TrimSpace(strings.TrimPrefix(line, "\ufeff")) }

// value is a setting's value without spaces, quotes or a trailing comment.
func value(v string) string {
	v, _, _ = strings.Cut(v, "#")
	return strings.Trim(strings.TrimSpace(v), `"`)
}

// readText reads a config file as text, and reports whether it was UTF-16,
// which PowerShell 5 writes with ">". A missing file is empty.
func readText(path string) (text string, wide bool, err error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	if len(b) >= 2 && b[0] == 0xFF && b[1] == 0xFE {
		u := make([]uint16, (len(b)-2)/2)
		for i := range u {
			u[i] = binary.LittleEndian.Uint16(b[2+2*i:])
		}
		return string(utf16.Decode(u)), true, nil
	}
	return string(b), false, nil
}

// utf16LE encodes s as UTF-16 with a byte order mark, as Windows tools expect.
func utf16LE(s string) []byte {
	b := []byte{0xFF, 0xFE}
	for _, r := range utf16.Encode([]rune(s)) {
		b = binary.LittleEndian.AppendUint16(b, r)
	}
	return b
}

// ListTasks lists the Windows user's scheduled tasks, one CSV line each, with
// the command each runs.
func ListTasks() (string, error) {
	return Command("schtasks.exe", "/query", "/fo", "csv", "/v", "/nh")
}

// StartsWSL reports whether a task in ListTasks' output starts the
// distribution, such as "wsl.exe -d Ubuntu --exec /bin/true". With distro ""
// any task that runs wsl.exe with options counts.
func StartsWSL(tasks, distro string) bool {
	re := regexp.MustCompile(`(?i)\bwsl(\.exe)?"*\s+-`)
	if distro != "" {
		re = regexp.MustCompile(`(?i)\bwsl(\.exe)?"*\s+.*(-d|--distribution)\s+"*` + regexp.QuoteMeta(distro) + `("|\s|,|$)`)
	}
	for _, line := range strings.Split(tasks, "\n") {
		if re.MatchString(strings.TrimRight(line, "\r")) {
			return true
		}
	}
	return false
}
