package service

import (
	"encoding/xml"
	"strings"
	"testing"
)

var spec = Spec{
	Name:    "tender",
	Program: "/Library/Application Support/Tender/bin/tender",
	Args:    []string{"run", `50%$HOME"x"`},
	Env:     map[string]string{"TENDER_CONFIG": "/etc/tender/a b.json", "A": "<&>"},
}

func TestRenderUnitQuotes(t *testing.T) {
	unit := renderUnit(spec)
	for _, want := range []string{
		`ExecStart="/Library/Application Support/Tender/bin/tender" run "50%%$$HOME\"x\""`,
		"Environment=A=<&>\n",
		`Environment="TENDER_CONFIG=/etc/tender/a b.json"`,
		"Restart=on-failure\n",
		"KillMode=process\n",
		"StartLimitIntervalSec=0\n",
		"WantedBy=multi-user.target\n",
	} {
		if !strings.Contains(unit, want) {
			t.Errorf("unit lacks %q:\n%s", want, unit)
		}
	}
	if strings.Index(unit, "Environment=A=") > strings.Index(unit, "Environment=\"TENDER") {
		t.Error("environment is not sorted, so the unit changes between installs")
	}
}

func TestRenderPlistIsValidXMLWithArgsInOrder(t *testing.T) {
	var doc struct {
		Dict struct {
			Inner []string `xml:",any"`
		} `xml:"dict"`
	}
	p := renderPlist(spec)
	if err := xml.Unmarshal([]byte(p), &doc); err != nil {
		t.Fatalf("plist is not XML: %v\n%s", err, p)
	}
	for _, want := range []string{
		"<string>com.hickoryflow.tender</string>",
		"\t\t<string>/Library/Application Support/Tender/bin/tender</string>\n\t\t<string>run</string>\n\t\t<string>50%$HOME&#34;x&#34;</string>\n",
		"<key>A</key>\n\t\t<string>&lt;&amp;&gt;</string>",
		"<key>SuccessfulExit</key>\n\t\t<false/>",
		"<key>AbandonProcessGroup</key>\n\t<true/>",
		"<string>/Library/Logs/Tender/tender.log</string>",
	} {
		if !strings.Contains(p, want) {
			t.Errorf("plist lacks %q:\n%s", want, p)
		}
	}
}

func TestWSLRelease(t *testing.T) {
	for release, want := range map[string][2]bool{
		"5.15.167.4-microsoft-standard-WSL2\n": {true, false},
		"6.6.36.6-microsoft-standard-WSL2+":    {true, false},
		"4.4.0-19041-Microsoft":                {true, true},
		"6.1.190+":                             {false, false},
		"6.8.0-49-generic":                     {false, false},
	} {
		wsl, v1 := wslRelease(release)
		if [2]bool{wsl, v1} != want {
			t.Errorf("wslRelease(%q) = %v, %v; want %v", release, wsl, v1, want)
		}
	}
}

func TestSpecValidate(t *testing.T) {
	for _, s := range []Spec{{Name: "", Program: "/x"}, {Name: "a/b", Program: "/x"}, {Name: "tender", Program: "tender"}} {
		if s.validate() == nil {
			t.Errorf("%+v validated", s)
		}
	}
}

// launchctlPrint is trimmed `launchctl print` output from macOS 27.2 for a
// running job. Nested blocks repeat "state" with other values.
const launchctlPrint = "system/com.hickoryflow.tender = {\n" +
	"\tactive count = 1\n\tstate = running\n\tprogram = /usr/local/bin/tender\n" +
	"\tpid = 3511\n\tlast exit code = (never exited)\n" +
	"\tresource coalition = {\n\t\tID = 1547\n\t\tstate = active\n\t}\n" +
	"\tjob state = running\n}\n"

func TestParsePrint(t *testing.T) {
	if running, pid := parsePrint(launchctlPrint); !running || pid != 3511 {
		t.Errorf("running job parsed as running=%v pid=%d", running, pid)
	}
	waiting := strings.Replace(launchctlPrint, "state = running", "state = not running", 1)
	if running, pid := parsePrint(waiting); running || pid != 0 {
		t.Errorf("stopped job parsed as running=%v pid=%d", running, pid)
	}
}
