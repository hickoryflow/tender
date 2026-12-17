package wslsetup

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/service"
)

// ErrRestart means WSL must restart before the node can join: systemd is not
// running yet, or .wslconfig changed since WSL started.
var ErrRestart = errors.New(`WSL must restart to finish setting up. In Windows, open PowerShell and run "wsl --shutdown", then open Ubuntu again and paste the same line. The join code is still unused`)

// Paths and probes that tests replace.
var (
	wslConfPath = "/etc/wsl.conf"
	// restartMarker is on /run, which is empty after WSL restarts, so it
	// stays only until the restart that applies the settings Prepare wrote.
	restartMarker  = "/run/tender-wsl-restart"
	systemdRunning = func() bool {
		fi, err := os.Stat("/run/systemd/system")
		return err == nil && fi.IsDir()
	}
)

// TaskName is the Windows scheduled task that starts distro at sign-in.
func TaskName(distro string) string { return "Start WSL for Tender (" + distro + ")" }

// distroRe is what WSL allows in a distribution name.
var distroRe = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

// setting is one line of a WSL config file.
type setting struct{ section, key, value string }

// Prepare sets up this WSL distribution and Windows to run a node. It turns
// on systemd in /etc/wsl.conf, keeps WSL running with no window open and, on
// Windows 11 22H2 or newer, shares Windows' network through .wslconfig, and
// adds a task that starts the distribution when the Windows user signs in.
// It merges into existing files, so other settings stay, and does nothing
// that is already done. It writes what it did to out, and returns ErrRestart
// while WSL needs a restart to apply the settings. It needs root.
func Prepare(out io.Writer) error {
	if _, err := service.New(); errors.Is(err, service.ErrWSL1) {
		return err
	}
	changed := false

	conf := ReadConfig(wslConfPath)
	if !strings.EqualFold(conf["boot.systemd"], "true") {
		if err := update(wslConfPath, []setting{{"boot", "systemd", "true"}}); err != nil {
			return fmt.Errorf("turning on systemd in %s: %w", wslConfPath, err)
		}
		fmt.Fprintf(out, "Turned on systemd in %s, so Tender can run as a service.\n", wslConfPath)
		changed = true
	}

	profile := ProfileDir()
	if profile == "" {
		fmt.Fprintln(out, `Couldn't reach Windows from WSL, so Windows is not set up to keep this node running. Run "tender doctor" for what to do.`)
	} else {
		c, err := windowsConfig(out, filepath.Join(profile, ".wslconfig"))
		if err != nil {
			return err
		}
		changed = changed || c
		startupTask(out, profile)
	}

	if changed {
		if err := os.WriteFile(restartMarker, nil, 0o644); err != nil {
			return err
		}
	}
	if _, err := os.Stat(restartMarker); err == nil {
		return ErrRestart
	}
	if !systemdRunning() {
		return errors.New(`systemd is turned on in /etc/wsl.conf, but WSL did not start it. In Windows, run "wsl --update" and then "wsl --shutdown", open Ubuntu again and paste the same line. The join code is still unused`)
	}
	return nil
}

// windowsConfig merges what a node needs into .wslconfig and reports whether
// it changed the file.
func windowsConfig(out io.Writer, path string) (bool, error) {
	have := ReadConfig(path)
	var want []setting
	if !negative(have["general.instanceidletimeout"]) {
		want = append(want, setting{"general", "instanceIdleTimeout", "-1"})
	}
	if !negative(have["wsl2.vmidletimeout"]) {
		want = append(want, setting{"wsl2", "vmIdleTimeout", "-1"})
	}
	mode := strings.ToLower(have["wsl2.networkingmode"])
	mirrored := mirroredSupported()
	if mirrored && (mode == "" || mode == "nat") {
		want = append(want, setting{"wsl2", "networkingMode", "mirrored"})
	}
	if len(want) > 0 {
		if err := update(path, want); err != nil {
			return false, fmt.Errorf("updating %s: %w", path, err)
		}
		fmt.Fprintf(out, "Set WSL to keep running with no window open")
		if mirrored && (mode == "" || mode == "nat") {
			fmt.Fprintf(out, " and to share Windows' network")
		}
		fmt.Fprintf(out, " (%s).\n", path)
	}
	switch {
	case !mirrored && mode != "mirrored":
		fmt.Fprintln(out, "This version of Windows can't share its network with WSL; that needs Windows 11 22H2 or newer. So that Roundhouse can reach this computer, install Tailscale inside Ubuntu, not only in Windows, before you join.")
	case mode != "" && mode != "nat" && mode != "mirrored":
		fmt.Fprintf(out, "Left networkingMode=%s in %s as it is. If Roundhouse can't reach this computer, change it to mirrored.\n", have["wsl2.networkingmode"], path)
	}
	return len(want) > 0, nil
}

func negative(v string) bool {
	n, err := strconv.Atoi(v)
	return err == nil && n < 0
}

// mirroredSupported reports whether Windows can share its network with WSL:
// Windows 11 22H2, build 22621, or newer.
func mirroredSupported() bool {
	ver, err := Command("cmd.exe", "/c", "ver")
	if err != nil {
		return false
	}
	m := regexp.MustCompile(`\d+\.\d+\.(\d+)`).FindStringSubmatch(ver)
	if m == nil {
		return false
	}
	build, _ := strconv.Atoi(m[1])
	return build >= 22621
}

// startupTask adds the Windows task that starts this distribution when the
// user signs in, unless one already does. A task that fails is reported, not
// returned: the node still runs, it only stays off after a restart until
// someone opens WSL.
func startupTask(out io.Writer, profile string) {
	distro := Distro()
	fail := func(why string) {
		fmt.Fprintf(out, "Couldn't add a Windows task that starts WSL when you sign in (%s). Until there is one, open Ubuntu once after Windows restarts. Run \"tender doctor\" for what to do.\n", why)
	}
	if !distroRe.MatchString(distro) {
		fail(fmt.Sprintf("this WSL distribution's name, %q, was not found", distro))
		return
	}
	if tasks, err := ListTasks(); err == nil && StartsWSL(tasks, distro) {
		return
	}
	user, err := Command("cmd.exe", "/c", `echo %USERDOMAIN%\%USERNAME%`)
	user = strings.TrimSpace(user)
	if err != nil || user == "" || strings.Contains(user, "%") {
		fail("your Windows user name was not found")
		return
	}
	file := filepath.Join(profile, ".tender-wsl-task.xml")
	if err := os.WriteFile(file, utf16LE(taskXML(user, distro)), 0o644); err != nil {
		fail(err.Error())
		return
	}
	defer os.Remove(file)
	winFile, err := wslpathW(file)
	if err == nil {
		_, err = Command("schtasks.exe", "/create", "/tn", TaskName(distro), "/xml", winFile, "/f")
	}
	if err != nil {
		fail(err.Error())
		return
	}
	fmt.Fprintf(out, "Added the Windows task %q, which starts WSL when you sign in to Windows.\n", TaskName(distro))
}

// taskXML defines the startup task. The logon trigger names the user, because
// Windows lets only administrators add a task that runs when any user signs
// in, and WSL runs Windows programs without administrator rights.
func taskXML(user, distro string) string {
	esc := func(s string) string {
		var b strings.Builder
		xml.EscapeText(&b, []byte(s))
		return b.String()
	}
	u, d := esc(user), esc(distro)
	return `<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Starts the WSL distribution ` + d + ` when ` + u + ` signs in, so the Tender node in it keeps running.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>` + u + `</UserId>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>` + u + `</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT5M</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>C:\Windows\System32\wsl.exe</Command>
      <Arguments>-d ` + d + ` --exec /bin/true</Arguments>
    </Exec>
  </Actions>
</Task>
`
}

// update merges settings into a WSL config file, keeping everything else in
// it, its line endings and its encoding.
func update(path string, want []setting) error {
	text, wide, err := readText(path)
	if err != nil {
		return err
	}
	merged := merge(text, want)
	b := []byte(merged)
	if wide {
		b = utf16LE(merged)
	}
	return os.WriteFile(path, b, 0o644)
}

// merge sets each setting in an INI text: it replaces the key's line when the
// section has it, adds the line after the section's last key when not, and
// adds the section at the end when the text has none.
func merge(text string, want []setting) string {
	nl := "\n"
	if strings.Contains(text, "\r\n") {
		nl = "\r\n"
	}
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	for _, s := range want {
		section, end, found := "", -1, -1
		for i, line := range lines {
			t := trimLine(line)
			switch {
			case t == "" || t[0] == '#' || t[0] == ';':
			case t[0] == '[':
				section = sectionName(t)
				if section == s.section {
					end = i + 1
				}
			case section == s.section:
				end = i + 1
				if k, _, _ := strings.Cut(t, "="); strings.EqualFold(strings.TrimSpace(k), s.key) {
					found = i
				}
			}
		}
		line := s.key + "=" + s.value
		switch {
		case found >= 0:
			lines[found] = line
		case end >= 0:
			lines = slices.Insert(lines, end, line)
		default:
			if len(lines) > 0 && trimLine(lines[len(lines)-1]) != "" {
				lines = append(lines, "")
			}
			lines = append(lines, "["+s.section+"]", line)
		}
	}
	return strings.Join(lines, nl) + nl
}

// sectionName reads "[wsl2]" or "[wsl2] # comment" as "wsl2".
func sectionName(header string) string {
	name, _, _ := strings.Cut(header[1:], "]")
	return strings.ToLower(strings.TrimSpace(name))
}

func wslpathW(path string) (string, error) {
	out, err := execOutput("wslpath", "-w", path)
	return strings.TrimSpace(out), err
}
