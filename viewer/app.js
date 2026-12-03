// Interactive controller: <2 ms timeline scrubbing, playback speed, replay switcher, and JSON upload.
(async () => {
  const canvas = document.getElementById("viewport");
  const spark = document.getElementById("sparkline");
  const selectEl = document.getElementById("replay-select");
  const uploadEl = document.getElementById("replay-upload");
  const playBtn = document.getElementById("btn-play");
  const stepBtn = document.getElementById("btn-step");
  const speedEl = document.getElementById("speed-select");
  const scrubber = document.getElementById("scrubber");
  const tickLbl = document.getElementById("tick-label");

  const { manifest, plate } = await window.ArenaAssets.loadManifest();
  const index = await window.ArenaAssets.loadReplayIndex();

  let currentReplay = null;
  let frameIdx = 0;
  let playing = false;
  let lastTs = 0;

  function updateTelemetry() {
    if (!currentReplay || !currentReplay.frames.length) return;
    const f = currentReplay.frames[frameIdx];
    let crew = 0;
    for (let i = 0; i <= frameIdx; i++) crew += currentReplay.frames[i].reward;

    document.getElementById("pill-task").textContent = `Task: ${currentReplay.task}`;
    document.getElementById("pill-model").textContent = `Model: ${currentReplay.model}`;
    const stEl = document.getElementById("pill-status");
    stEl.textContent = currentReplay.success ? `SOLVED (${currentReplay.steps} steps)` : `TIMEOUT (${currentReplay.steps} steps)`;
    stEl.className = currentReplay.success ? "pill ok" : "pill";

    document.getElementById("val-seed").textContent = String(currentReplay.seed);
    document.getElementById("val-prog").textContent = `${(f.progress * 100).toFixed(1)}%`;
    document.getElementById("val-rew").textContent = f.reward.toFixed(3);
    document.getElementById("val-crew").textContent = crew.toFixed(2);
    document.getElementById("val-grp").textContent = f.gripper < 18 ? `CLOSED (${f.gripper})` : `OPEN (${f.gripper})`;
    document.getElementById("val-eez").textContent = `${(f.ee[2] * 100).toFixed(1)} cm`;
    document.getElementById("val-rz").textContent = `${(f.red[2] * 100).toFixed(1)} cm`;
    document.getElementById("val-bz").textContent = `${(f.blue[2] * 100).toFixed(1)} cm`;

    scrubber.value = String(frameIdx);
    tickLbl.textContent = `t=${frameIdx}/${currentReplay.frames.length - 1}`;
    window.ArenaRenderer.drawFrame(canvas, plate, manifest, currentReplay, frameIdx);
    window.ArenaRenderer.drawSparkline(spark, currentReplay, frameIdx);
  }

  function setReplay(rep) {
    currentReplay = rep;
    frameIdx = 0;
    playing = false;
    playBtn.textContent = "Play";
    scrubber.max = String(Math.max(0, rep.frames.length - 1));
    updateTelemetry();
  }

  for (const item of index) {
    const opt = document.createElement("option");
    opt.value = item.file;
    opt.textContent = `${item.task} — ${item.model}`;
    selectEl.appendChild(opt);
  }

  selectEl.addEventListener("change", async () => {
    if (!selectEl.value) return;
    setReplay(await window.ArenaAssets.loadReplay(selectEl.value));
  });

  uploadEl.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setReplay(JSON.parse(await file.text()));
  });

  scrubber.addEventListener("input", () => {
    frameIdx = Number(scrubber.value);
    updateTelemetry();
  });

  playBtn.addEventListener("click", () => {
    playing = !playing;
    playBtn.textContent = playing ? "Pause" : "Play";
    if (playing && currentReplay && frameIdx >= currentReplay.frames.length - 1) frameIdx = 0;
  });

  stepBtn.addEventListener("click", () => {
    if (!currentReplay) return;
    playing = false;
    playBtn.textContent = "Play";
    frameIdx = Math.min(currentReplay.frames.length - 1, frameIdx + 1);
    updateTelemetry();
  });

  function loop(ts) {
    if (playing && currentReplay && currentReplay.frames.length > 1) {
      const fps = 12 * Number(speedEl.value || 1);
      if (ts - lastTs >= 1000 / fps) {
        lastTs = ts;
        if (frameIdx < currentReplay.frames.length - 1) {
          frameIdx += 1;
          updateTelemetry();
        } else {
          playing = false;
          playBtn.textContent = "Play";
        }
      }
    }
    requestAnimationFrame(loop);
  }

  if (index.length > 0) {
    setReplay(await window.ArenaAssets.loadReplay(index[index.length - 1].file));
    selectEl.value = index[index.length - 1].file;
  }
  requestAnimationFrame(loop);
})();
