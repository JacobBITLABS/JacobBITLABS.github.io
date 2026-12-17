---
layout: post
title: "uCloud Monitor: a menu-bar window into our HPC cluster"
date: 2026-12-17 12:00:00+0100
description: Building a macOS menu-bar app for UCloud (cloud.sdu.dk) jobs — live utilization charts from a WebSocket nobody documented, a WidgetKit widget without Xcode, and auto-stop for idle GPU jobs.
tags: [macos, swift, hpc, ucloud]
categories: [tools]
related_publications: false
---

[UCloud](https://cloud.sdu.dk), SDU's interactive HPC platform, is my daily driver for running GPU based experiments. However, I kept losing my jobs in my browser tabs, which started to be increasingly inconvenient, making it a small irritation when monitoring GPU utilization and time left on the current job(s).

So I built [uCloud Monitor](https://github.com/schneiderkamplab/ucloud-monitor): a little menu-bar app for the Mac that shows every active job across my personal workspace _and_ all my projects, with the same live utilization charts the UCloud web app draws — CPU, memory, network, GPU utilization, GPU memory — plus a real WidgetKit widget, finish notifications, and automatic stopping of idle jobs.

<div class="row justify-content-sm-center">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/popover.png" title="The uCloud Monitor popover" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    The popover: job list on the left with your own runs on top, the featured job's telemetry on the right. These screenshots come from the app's built-in <code>--demo</code> mode — a fabricated fleet of jobs, so the pictures show the app rather than anyone's real workloads.
</div>

## The charts were hiding in a WebSocket

The first prototype polled the obvious API and stayed disappointingly empty: `jobs.retrieveUtilization`, the endpoint you would expect the charts to come from, simply does not exist on the production cloud.sdu.dk deployment — it returns a 404. That could have been the end of the story.

Instead, the answer was already on screen. The utilization charts in the UCloud web app do not come from that endpoint at all — they arrive over the `jobs.follow` WebSocket, where log entries on the `ui` and `data` channels carry small widget packets (the format the frontend's `StreamProcessor.ts` parses), roughly every 0.3 seconds. So the Swift app now does exactly what the web browser does: subscribes to the job's stream, parses the same packets, and plots the same numbers. No SSH, no scraping, no backend changes — it is the platform's own mechanism, which also means the charts keep working wherever the platform works.

## The widget was its own small adventure

The WidgetKit part ("UCloud jobs", small/medium/large) is built without Xcode — plain `swiftc` through a build script — and getting macOS to actually _register_ the extension took some archaeology. Three things had to be true at once: the extension binary must be linked with the `_NSExtensionMain` entry point (without it, `WidgetBundle.main()` returns and the process dies silently), it must be sandboxed, and chronod only caches widget descriptors for Apple-issued signatures. And since a sandboxed extension can share no file with its host without a provisioning profile, the menu-bar app publishes the snapshot to a tiny loopback HTTP server that the widget fetches from. It works: star any job in the popover and that job's live telemetry becomes the widget's, its chart pills are tappable, and each size remembers its own chart.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/widget-medium.png" title="Medium desktop widget" class="img-fluid rounded z-depth-1" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/ucloud-monitor/widget-large.png" title="Large desktop widget" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    The desktop widget in medium and large — live plot, hero number, colored-dot rows for the other running jobs.
</div>

## The boring features that turned out to matter

Beyond the shiny charts, the parts I use most are the quiet ones:

- **Auto-stop for idle jobs** — a job counts as idle while it stays below 5 % of its allocated cores (the GPU must be quiet too), and when the timer runs out the job is stopped through the API and the allocation is released. Separate rules for GPU and CPU machines.
- **Finish notifications** — a native banner when one of my jobs succeeds, fails or expires, so I stop refreshing the browser tab out of anxiety.
- **status.cloud.sdu.dk watching** — the status page is hand-rolled HTML with no API, so the app parses it every few minutes; the menu-bar label grows a ⚠ during incidents.
- **A `vscode` button** — one click and the job opens in a fresh VS Code window over Remote-SSH, with the `ucloud` Host entry in `~/.ssh/config` written when it is missing.

The app reuses the UCloud CLI's login (it reads `~/.config/ucloud/config.yaml` on every poll, so re-logging in is picked up live), and first-run sign-in goes through Peter Schneider-Kamp's `connect --web` flow from his `cli-web-login` branch — the flow that made CLI login possible on our installation in the first place.

It started, as these things do, as "a little script to create jobs on UCloud" and grew into the thing I now open forty times a day. The source, the README (including the full table of which UCloud mechanism each feature is built on), and a notarized universal `.dmg` are on GitHub: [schneiderkamplab/ucloud-monitor](https://github.com/schneiderkamplab/ucloud-monitor).
