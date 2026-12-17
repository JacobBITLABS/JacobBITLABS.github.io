---
layout: page
title: uCloud Monitor
description: A macOS menu-bar monitor for UCloud (cloud.sdu.dk) HPC jobs — live utilization charts, a WidgetKit widget, and auto-stop for idle jobs
img: assets/img/ucloud-monitor/popover.png
github: https://github.com/schneiderkamplab/ucloud-monitor
importance: 2
category: work
related_publications: false
---

Most of my GPU hours live on [UCloud](https://cloud.sdu.dk) — SDU's interactive HPC system — but keeping an eye on the jobs meant keeping a browser tab open and clicking into every machine one at a time. **uCloud Monitor** is a little menu-bar app that brings the cluster to the Mac: a Stocks-style dashboard of everything running, with the same live utilization charts the UCloud web app shows, plus a real desktop widget, finish notifications and automatic clean-up of idle jobs.

<div class="row justify-content-sm-center">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/popover.png" title="The uCloud Monitor popover: job list and live utilization detail" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    The menu-bar popover: your own runs on top of the list, the featured job's telemetry on the right — tabbed live chart (CPU, GPU, VRAM, memory, network), a stat grid, one-click SSH copy, a <code>vscode</code> button that opens the job over Remote-SSH, and a "+ time" allocation extender. (Screenshot from the built-in <code>--demo</code> mode, showing a fabricated fleet of jobs rather than anyone's real workloads.)
</div>

## What it does

- **Stocks-style popover** — job list on the left (your own runs pinned to the top with a `you` chip), big detail pane on the right with a tabbed live chart and a stat grid below. The time-left chip turns orange under one hour.
- **An "Everything" scope** — the personal workspace plus _all_ your UCloud projects fetched in parallel, combined with a user filter (all users / only me / a specific person). In a shared lab project that is the difference between eight cards and your one.
- **A real WidgetKit widget** ("UCloud jobs", small/medium/large) — a glanceable of your jobs styled after the stock Notification-Centre widgets, with a live plot, colored-dot rows and a hero number. Click the star on any job row (yours or a colleague's) and that job becomes the widget job, with its own live telemetry stream. The chart pills inside the widget are tappable and each size remembers its own chart.
- **Auto-stop for idle jobs** — two independent rules, one for GPU machines and one for CPU machines. A job counts as idle while it stays below 5 % of its allocated cores (the GPU must be quiet too); when the timer runs out the job is stopped through the API and the allocation is released.
- **Finish notifications** — native macOS banners when one of your jobs succeeds, fails or expires.
- **status.cloud.sdu.dk watching** — the status page (hand-rolled HTML, no API) is parsed every few minutes; a pill in the popover footer shows the current state, the menu-bar label grows a ⚠ during incidents, and a notification fires whenever the page's state changes.
- **Small time-savers** — a `vscode` button that opens the job in a fresh VS Code window over Remote-SSH (writing the `ucloud` Host entry in `~/.ssh/config` when it is missing), "+ time" allocation extension via `jobs.extend`, a red **expired** state for jobs that have run out but are still listed, and UCloud links that prefer Chrome while leaving Safari as the system default.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/widget-medium.png" title="Medium desktop widget" class="img-fluid rounded z-depth-1" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/widget-large.png" title="Large desktop widget" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    The WidgetKit widget in medium and large — glass surfaces, big hero number, colored-dot rows for the other running jobs.
</div>

## How the charts are possible at all

The interesting bit: the utilization data does **not** come from the obvious API. `jobs.retrieveUtilization` — the endpoint you would expect the charts to come from — simply does not exist on the production cloud.sdu.dk deployment (it returns 404). The way the web app gets its numbers is the `jobs.follow` WebSocket: log entries on the `ui`/`data` channels carry small _widget packets_ (the same format the frontend's `StreamProcessor.ts` parses), and `utilization-data` rows feed the plots, at roughly 0.3 s cadence.

`Sources/VizStream.swift` is a Swift port of exactly that client — subscribe frame, packet parser, tab ordering and all — so the menu-bar app shows precisely what the web app shows. The same stream also powers idle detection for the auto-stop rules: a second follow stream rotates across your own running jobs so idle detection works on production even without the utilization endpoint. Everything is built on the platform's own mechanisms — the CLI's refresh-token flow (`POST /auth/refresh`), the `Project`-scoped `jobs.browse` — and first-run sign-in goes through a bundled UCloud CLI build with the `connect --web` flow from Peter Schneider-Kamp's `cli-web-login` branch.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/settings.png" title="Settings page inside the popover" class="img-fluid rounded z-depth-1" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/status.png" title="status.cloud.sdu.dk overview sheet" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    Left: Settings — auto-stop rules per machine type, finish notifications and refresh cadence. Right: the status.cloud.sdu.dk overview sheet.
</div>

## Building it without Xcode

The whole app — popover, WidgetKit extension, floating glass card — is built with plain `swiftc` through `build.sh`. Getting a widget extension registered without Xcode took some archaeology, now documented in the README so it does not have to be rediscovered: the appex must be linked with the `_NSExtensionMain` entry point, it must be sandboxed (data reaches it over a tiny loopback HTTP server, since a sandboxed extension can share no file with its host without a provisioning profile), and chronod only caches widget descriptors for Apple-issued signatures, so the build script picks up an "Apple Development" identity automatically.

## Try it

```bash
git clone https://github.com/schneiderkamplab/ucloud-monitor.git
cd ucloud-monitor
./build.sh
cp -R build/ucloud-monitor.app /Applications/ && open /Applications/ucloud-monitor.app
```

Requires the UCloud CLI to be logged in once (`ucloud connect`; `ucloud connect --web` on installations without the external CLI login service). `--demo` runs the entire app on a fabricated fleet of jobs, projects and telemetry — no network, nothing persisted — which is how the screenshots above were made. A universal, notarized `.dmg` comes out of `release.sh`. The source is on GitHub: [schneiderkamplab/ucloud-monitor](https://github.com/schneiderkamplab/ucloud-monitor).
