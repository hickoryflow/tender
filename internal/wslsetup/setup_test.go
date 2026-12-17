package wslsetup

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeWindows stands in for Windows as WSL sees it: a C: drive under a temp
// directory, and cmd.exe, schtasks.exe and wslpath stubs on PATH. schtasks
// records each call in calls.log, keeps the task XML it was given in
// task.xml, and lists the tasks it created.
func fakeWindows(t *testing.T, version string) (dir, profile string) {
	t.Helper()
	dir = t.TempDir()
	profile = filepath.Join(dir, "c", "Users", "jane")
	if err := os.MkdirAll(profile, 0o755); err != nil {
		t.Fatal(err)
	}
	stubs := map[string]string{
		"cmd.exe": `case "$2" in
"echo %USERPROFILE%") printf 'C:\\Users\\jane\r\n' ;;
ver) printf '\r\nMicrosoft Windows [Version ` + version + `]\r\n' ;;
"echo %USERDOMAIN%\\%USERNAME%") printf 'PC\\jane\r\n' ;;
*) exit 1 ;;
esac`,
		"wslpath": `case "$1" in
-u) [ "$2" = 'C:\Users\jane' ] && printf '%s\n' "` + profile + `" ;;
-w) if [ "$2" = / ]; then printf '%s\n' '\\wsl.localhost\Test-Distro\'; else printf 'C:\\Users\\jane\\%s\n' "$(basename "$2")"; fi ;;
esac`,
		"schtasks.exe": `printf '%s|' "$@" >>"` + dir + `/calls.log"; echo >>"` + dir + `/calls.log"
case "$1" in
/query) cat "` + dir + `/tasks.csv" 2>/dev/null; printf '"\\PC\\Other","N/A","Ready","C:\\Program Files\\x.exe"\r\n' ;;
/create) xml="$5"; cp "` + profile + `/${xml##*\\}" "` + dir + `/task.xml"
  printf '"\\%s","N/A","Ready","C:\\Windows\\System32\\wsl.exe -d Test-Distro --exec /bin/true"\r\n' "$3" >>"` + dir + `/tasks.csv" ;;
esac`,
	}
	bin := filepath.Join(dir, "bin")
	os.Mkdir(bin, 0o755)
	for name, body := range stubs {
		if err := os.WriteFile(filepath.Join(bin, name), []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	t.Setenv("WSL_DISTRO_NAME", "") // as under sudo

	old := []string{driveC, wslConfPath, restartMarker}
	oldRunning := systemdRunning
	t.Cleanup(func() {
		driveC, wslConfPath, restartMarker = old[0], old[1], old[2]
		systemdRunning = oldRunning
	})
	driveC = filepath.Join(dir, "c")
	wslConfPath = filepath.Join(dir, "wsl.conf")
	restartMarker = filepath.Join(dir, "restart")
	return dir, profile
}

func read(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestPrepareWindows11(t *testing.T) {
	dir, profile := fakeWindows(t, "10.0.22631.4602")
	wslconfig := filepath.Join(profile, ".wslconfig")
	os.WriteFile(wslconfig, []byte("# mine\r\n[wsl2]\r\nmemory=8GB\r\nvmIdleTimeout = 60000\r\n\r\n[experimental]\r\nautoMemoryReclaim=gradual\r\n"), 0o644)
	os.WriteFile(wslConfPath, []byte("[network]\nhostname=box\n"), 0o644)
	systemdRunning = func() bool { return false }

	// First run: everything is set, and WSL must restart before joining.
	if err := Prepare(io.Discard); !errors.Is(err, ErrRestart) {
		t.Fatalf("first run: %v, want ErrRestart", err)
	}
	wantCfg := "# mine\r\n[wsl2]\r\nmemory=8GB\r\nvmIdleTimeout=-1\r\nnetworkingMode=mirrored\r\n\r\n[experimental]\r\nautoMemoryReclaim=gradual\r\n\r\n[general]\r\ninstanceIdleTimeout=-1\r\n"
	if got := read(t, wslconfig); got != wantCfg {
		t.Errorf(".wslconfig:\n%q\nwant\n%q", got, wantCfg)
	}
	if got, want := read(t, wslConfPath), "[network]\nhostname=box\n\n[boot]\nsystemd=true\n"; got != want {
		t.Errorf("wsl.conf: %q, want %q", got, want)
	}
	if got, want := read(t, dir+"/calls.log"), "/query|/fo|csv|/v|/nh|\n/create|/tn|Start WSL for Tender (Test-Distro)|/xml|C:\\Users\\jane\\.tender-wsl-task.xml|/f|\n"; got != want {
		t.Errorf("schtasks calls:\n%s\nwant\n%s", got, want)
	}
	task, _, err := readText(dir + "/task.xml")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"<LogonTrigger>\n      <Enabled>true</Enabled>\n      <UserId>PC\\jane</UserId>", // scoped to the user, so no admin rights are needed
		"<LogonType>InteractiveToken</LogonType>",
		"<Arguments>-d Test-Distro --exec /bin/true</Arguments>",
	} {
		if !strings.Contains(task, want) {
			t.Errorf("task XML lacks %q:\n%s", want, task)
		}
	}
	if _, err := os.Stat(profile + "/.tender-wsl-task.xml"); err == nil {
		t.Error("the task XML was left in the Windows profile")
	}

	// Rerun without the restart: still asks for it, changes nothing.
	if err := Prepare(io.Discard); !errors.Is(err, ErrRestart) {
		t.Fatalf("rerun before restart: %v, want ErrRestart", err)
	}

	// After "wsl --shutdown" /run is empty and systemd runs: ready to join.
	os.Remove(restartMarker)
	systemdRunning = func() bool { return true }
	if err := Prepare(io.Discard); err != nil {
		t.Fatalf("run after restart: %v", err)
	}
	if read(t, wslconfig) != wantCfg || strings.Count(read(t, dir+"/calls.log"), "/create") != 1 {
		t.Error("a rerun changed .wslconfig or added the task again")
	}
	if _, err := os.Stat(restartMarker); err == nil {
		t.Error("a rerun that changed nothing asked for another restart")
	}

	// systemd turned on but WSL did not start it, such as an old WSL: say so
	// instead of asking for restarts forever.
	systemdRunning = func() bool { return false }
	if err := Prepare(io.Discard); err == nil || errors.Is(err, ErrRestart) || !strings.Contains(err.Error(), "wsl --update") {
		t.Fatalf("systemd not started after restart: %v", err)
	}
}

func TestPrepareWindows10(t *testing.T) {
	_, profile := fakeWindows(t, "10.0.19045.5247")
	// PowerShell 5 writes UTF-16 with "notepad" or ">", and WSL reads it.
	wslconfig := filepath.Join(profile, ".wslconfig")
	os.WriteFile(wslconfig, utf16LE("[wsl2]\r\nmemory=4GB\r\n"), 0o644)
	os.WriteFile(wslConfPath, []byte("[boot]\nsystemd=true\n"), 0o644)
	systemdRunning = func() bool { return true }

	var out strings.Builder
	if err := Prepare(&out); !errors.Is(err, ErrRestart) {
		t.Fatalf("got %v, want ErrRestart for the changed .wslconfig", err)
	}
	b := read(t, wslconfig)
	got, wide, _ := readText(wslconfig)
	if want := "[wsl2]\r\nmemory=4GB\r\nvmIdleTimeout=-1\r\n\r\n[general]\r\ninstanceIdleTimeout=-1\r\n"; !wide || got != want || b[0] != 0xFF {
		t.Errorf(".wslconfig (UTF-16 %v): %q, want %q", wide, got, want)
	}
	if !strings.Contains(out.String(), "Tailscale") {
		t.Errorf("output does not point Windows 10 to Tailscale:\n%s", out.String())
	}
	if read(t, wslConfPath) != "[boot]\nsystemd=true\n" {
		t.Error("wsl.conf changed although systemd was already on")
	}
}
