# Winda for Windows

Winda turns a Windows computer into a local AI chat server for your network.
Every user message is processed by Gemma 4 E2B through a separately installed
Ollama service. Gemma can call Google AI Mode through the Chrome profile already
signed in on the Windows computer, then cleans and rewrites the result before it
is shown in Winda.

**Ollama and Gemma are installed separately and are not bundled into Winda's
EXE or installer.** Python, Node.js, and a source checkout are not required.

## Install

1. Install [Ollama for Windows](https://ollama.com/download).
2. Open a terminal and download Gemma 4 E2B:

   ```powershell
   ollama pull gemma4:e2b
   ```

   Keep Ollama running in the background. Winda connects to its local API at
   `http://127.0.0.1:11434`.
3. Download and run **Winda-Setup.exe** from the
   [GitHub Releases page](https://github.com/bigabius-source/winda/releases).
4. Make sure Google Chrome 144 or newer is installed and signed in to the Google
   account you want Winda to use.
5. In Chrome, open `chrome://inspect/#remote-debugging`.
6. Enable **Remote debugging**. Chrome may ask you to confirm the security
   implications; approve the setting.
7. Launch Winda from the desktop shortcut.
8. When Winda first connects, Chrome displays a permission prompt. Click
   **Allow**. Chrome may show a banner while Winda is controlling the browser;
   this is expected.
9. Copy the LAN address and eight-digit PIN printed in the Winda console.
10. On your phone, connected to the same Wi-Fi/LAN, open the address (for example
   `http://192.168.80.73:8765`) and enter the PIN.

Winda opens Google AI Mode in the existing Chrome profile if it is not already
open. Keep Chrome running while using Winda. Google sign-in, CAPTCHA, account
eligibility, and regional availability remain controlled by Google; complete
any required challenge directly in Chrome.

## How it works

- The Winda Windows app serves a responsive chat page on port **8765**.
- The app connects to the existing Chrome profile using Playwright's
  `remote-debugging://chrome` support.
- Every request first goes through Gemma via the local Ollama API.
- When needed, Gemma invokes Winda's Google AI Mode tool; the result is returned
  to Gemma for cleanup and rewriting before the final answer reaches the device.
- Images and source links are retained by Winda separately from the model text.
- Requests are serialized because they share one Chrome tab/session.

The connection is local to the Windows computer. Winda does not expose Chrome's
debugging port to the LAN.

## Security

The LAN chat requires the PIN printed in the Winda console. Anyone with both
network access and the PIN can use the connected Google session, so:

- use Winda only on a trusted private network;
- do not share the PIN with untrusted people;
- do not expose port 8765 through router port forwarding or a public reverse proxy;
- stop Winda when you are not using it.

Chrome's own Remote debugging enablement and per-session **Allow** prompt are
intentional security controls and are not bypassed by Winda.

## Automatic updates

The desktop shortcut starts `Winda.exe`, a small Windows launcher. At startup it
checks the latest stable GitHub release. If a newer version exists, it downloads
the application package, verifies its SHA-256 checksum, installs it into a
separate version directory, and switches to it only after validation. The
previous version remains available for rollback.

If GitHub is unavailable or an update cannot be verified, the installed version
is launched instead. You can also start Winda without checking for updates by
running `Winda.exe --no-update`.

## User data and upgrades

Winda keeps its local access PIN and any retained user data in
`%USERPROFILE%\.local2`. Application updates do not overwrite this directory.
Uninstalling Winda does not delete the data directory; remove it manually only
if you intentionally want to erase local Winda data.

## Troubleshooting

- **Ollama is unavailable:** start the Ollama application and check that
  `http://127.0.0.1:11434` responds.
- **Gemma 4 E2B is missing:** run `ollama pull gemma4:e2b` in a terminal.
- **Chrome connection is not available:** check that Chrome 144+ is running and
  Remote debugging is enabled at `chrome://inspect/#remote-debugging`.
- **Chrome asks for permission:** click **Allow**. Winda cannot and should not
  bypass this prompt.
- **Google shows a CAPTCHA or sign-in page:** complete it in the existing Chrome
  window, then retry the request.
- **Phone cannot open the page:** make sure both devices are on the same LAN,
  use the exact address printed by Winda, and allow Winda through Windows
  Firewall on private networks.
- **An update cannot be downloaded:** Winda starts the currently installed
  version and tries again on the next launch.

## Building

Windows releases are built by GitHub Actions. The Windows application package contains the lightweight bridge runtime and
updater; it does not bundle Ollama, Gemma weights, or a second browser.
