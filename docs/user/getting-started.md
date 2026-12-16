# Getting started

Tender lets a computer run Roundhouse's AI models. You set it up once, and after that Roundhouse decides which models the computer runs.

## Before you start

- Roundhouse is running, and this computer can reach its address.
- In the Roundhouse console, open **Nodes**, press **Add a machine** and copy the line it shows. It looks like `sudo tender join https://... <code>` and works once, for one hour.
- If the computer has an NVIDIA graphics card, its driver is installed.

Then follow the section for your computer. Type each line into a terminal and press Enter.

## Mac (M1 or newer)

1. Open **Terminal**. If you don't have Homebrew, install it from [brew.sh](https://brew.sh).
2. Install the tools and sign in to GitHub (Tender's code is private):

   ```sh
   brew install go gh git
   gh auth login
   ```

3. Get Tender and install it. It asks for your Mac password.

   ```sh
   gh repo clone hickoryflow/tender && cd tender
   sh scripts/install.sh
   ```

4. Paste the line you copied from Roundhouse.
5. Check it: `tender status` should say the computer is connected.

## Linux (Ubuntu or Debian)

1. Install the tools and sign in to GitHub:

   ```sh
   sudo apt update && sudo apt install -y golang-go gh git
   gh auth login
   ```

2. Get Tender and install it:

   ```sh
   gh repo clone hickoryflow/tender && cd tender
   sh scripts/install.sh
   ```

3. Paste the line you copied from Roundhouse.
4. Check it: `tender status` should say the computer is connected.

## Windows (through WSL)

Tender runs inside WSL, which is Linux inside Windows. Do this once in Windows first.

1. Open **PowerShell as administrator** and install Ubuntu. Restart if it asks, then open **Ubuntu** from the Start menu and pick a username and password.

   ```powershell
   wsl --install -d Ubuntu
   ```

2. Keep Linux running and reachable from your network. In PowerShell, run `notepad $HOME\.wslconfig`, paste this, and save:

   ```ini
   [general]
   instanceIdleTimeout=-1

   [wsl2]
   vmIdleTimeout=-1
   networkingMode=mirrored
   ```

   `networkingMode=mirrored` needs Windows 11. On Windows 10, leave that line out and connect the PC to Roundhouse with Tailscale inside Ubuntu instead.

3. Turn on Linux's service manager. In Ubuntu, run:

   ```sh
   printf '[boot]\nsystemd=true\n' | sudo tee /etc/wsl.conf
   ```

   Then in PowerShell run `wsl --shutdown`, and open Ubuntu again.

4. Start Linux whenever you sign in to Windows. In PowerShell:

   ```powershell
   schtasks /create /tn "Start WSL for Tender" /sc onlogon /tr "wsl.exe -d Ubuntu --exec /bin/true"
   ```

5. Now follow the **Linux** steps above, inside Ubuntu.

For an NVIDIA card, install the driver in Windows only, not inside Ubuntu.

## Afterwards

- Tender starts by itself when the computer turns on.
- To give the computer a model, use the Roundhouse console: open **Nodes**, click the computer and choose a model.
- Everyday commands are in [Everyday use](everyday-use.md).
- To get a newer Tender, go to the `tender` folder, run `git pull` and `sh scripts/install.sh`, then restart the computer.
