// 1:1 Metric Canvas Renderer overlaying authentic MuJoCo plate with SO-101 kinematics, cubes, and tolerance rings.
window.ArenaRenderer = (() => {
  function worldToCanvas(x, y, manifest, w, h) {
    const b = manifest.workspace_bounds;
    // Camera azimuth=180 looks down with +X toward bottom (front of table) and +Y toward right
    const u = (y - b.y_min) / (b.y_max - b.y_min);
    const v = (x - b.x_min) / (b.x_max - b.x_min);
    return [u * w, v * h];
  }

  function metersToPx(m, manifest, w) {
    const b = manifest.workspace_bounds;
    return (m / (b.y_max - b.y_min)) * w;
  }

  function drawCube(ctx, pos, fill, stroke, label, manifest, w, h) {
    const [cx, cy] = worldToCanvas(pos[0], pos[1], manifest, w, h);
    const sz = metersToPx(manifest.cube_size_m, manifest, w);
    const zLift = Math.max(0, pos[2] - 0.015);
    const elevScale = 1.0 + zLift * 2.2;
    const drawSz = sz * elevScale;
    const shadowOff = zLift * 140;

    // Elevation drop shadow
    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
    ctx.fillRect(cx - drawSz / 2 + shadowOff + 2, cy - drawSz / 2 + shadowOff + 3, drawSz, drawSz);
    // Cube body
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.fillRect(cx - drawSz / 2, cy - drawSz / 2, drawSz, drawSz);
    ctx.strokeRect(cx - drawSz / 2, cy - drawSz / 2, drawSz, drawSz);
    // Crisp top bevel & height tag
    ctx.fillStyle = "rgba(255,255,255,0.22)";
    ctx.fillRect(cx - drawSz / 2 + 2, cy - drawSz / 2 + 2, drawSz - 4, 4);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(label, cx, cy + 3.5);
    ctx.restore();
  }

  function drawFrame(canvas, plate, manifest, replay, frameIdx) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(plate, 0, 0, w, h);

    // Subtle 5 cm metric grid overlay
    ctx.save();
    ctx.strokeStyle = "rgba(15, 23, 42, 0.09)";
    ctx.lineWidth = 1;
    for (let x = 0.10; x <= 0.351; x += 0.05) {
      const [, py] = worldToCanvas(x, 0, manifest, w, h);
      ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
    }
    for (let y = -0.20; y <= 0.201; y += 0.05) {
      const [px] = worldToCanvas(0.20, y, manifest, w, h);
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    }
    ctx.restore();

    const frame = replay.frames[frameIdx];
    if (!frame) return;

    // Draw task-specific precision target pads or stacking tolerance ring
    const tolPx = metersToPx(manifest.hard_tol_xy_m, manifest, w);
    if (replay.task === "three_pad_blitz") {
      const padColors = { red_cube: "#ef4444", blue_cube: "#3b82f6", yellow_cube: "#eab308" };
      for (const [k, pos] of Object.entries(manifest.pads)) {
        const [px, py] = worldToCanvas(pos[0], pos[1], manifest, w, h);
        ctx.save();
        ctx.strokeStyle = padColors[k];
        ctx.fillStyle = padColors[k] + "28";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.arc(px, py, tolPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.restore();
      }
    } else {
      const [bx, by] = worldToCanvas(frame.blue[0], frame.blue[1], manifest, w, h);
      ctx.save();
      ctx.strokeStyle = "#0ea5e9";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(bx, by, tolPx, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }

    // Draw EE path trail up to current frame
    ctx.save();
    ctx.strokeStyle = "rgba(14, 165, 233, 0.55)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= frameIdx; i++) {
      const [tx, ty] = worldToCanvas(replay.frames[i].ee[0], replay.frames[i].ee[1], manifest, w, h);
      if (i === 0) ctx.moveTo(tx, ty);
      else ctx.lineTo(tx, ty);
    }
    ctx.stroke();
    ctx.restore();

    // Draw cubes sorted by Z height so stacked red cube renders cleanly on top of blue cube!
    const cubes = [
      { pos: frame.yellow, fill: "#eab308", stroke: "#854d0e", label: "Y" },
      { pos: frame.blue, fill: "#2563eb", stroke: "#1e3a8a", label: "B" },
      { pos: frame.red, fill: "#dc2626", stroke: "#7f1d1d", label: "R" },
    ].sort((a, b) => a.pos[2] - b.pos[2]);
    for (const c of cubes) drawCube(ctx, c.pos, c.fill, c.stroke, c.label, manifest, w, h);

    // Draw SO-101 turquoise arm kinematic chain + parallel jaws
    const links = frame.links || [];
    if (links.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "#0f766e";
      ctx.lineWidth = 11;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      links.forEach((p, idx) => {
        const [lx, ly] = worldToCanvas(p[0], p[1], manifest, w, h);
        if (idx === 0) ctx.moveTo(lx, ly);
        else ctx.lineTo(lx, ly);
      });
      ctx.stroke();

      ctx.strokeStyle = "#4ea4b3";
      ctx.lineWidth = 6.5;
      ctx.stroke();
      ctx.restore();
    }

    // Draw end-effector crosshair + dynamic jaw separation reflecting gripper opening (0..55)
    const [ex, ey] = worldToCanvas(frame.ee[0], frame.ee[1], manifest, w, h);
    const jawGap = 6 + (frame.gripper / 55.0) * 14;
    ctx.save();
    ctx.strokeStyle = "#0f172a";
    ctx.fillStyle = "#38bdf8";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ex - jawGap, ey - 9); ctx.lineTo(ex - jawGap, ey + 9);
    ctx.moveTo(ex + jawGap, ey - 9); ctx.lineTo(ex + jawGap, ey + 9);
    ctx.stroke();
    ctx.beginPath(); ctx.arc(ex, ey, 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.restore();
  }

  function drawSparkline(canvas, replay, frameIdx) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const frames = replay.frames || [];
    if (frames.length < 2) return;

    const cum = [];
    let s = 0;
    for (const f of frames) { s += f.reward; cum.push(s); }
    const minR = Math.min(0, ...cum), maxR = Math.max(1, ...cum);
    const pad = 12;

    // Progress curve (cyan)
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    frames.forEach((f, i) => {
      const px = pad + (i / (frames.length - 1)) * (w - 2 * pad);
      const py = h - pad - f.progress * (h - 2 * pad);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Cumulative reward curve (green)
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    cum.forEach((v, i) => {
      const px = pad + (i / (frames.length - 1)) * (w - 2 * pad);
      const py = h - pad - ((v - minR) / Math.max(1e-6, maxR - minR)) * (h - 2 * pad);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Playhead marker
    const curX = pad + (frameIdx / (frames.length - 1)) * (w - 2 * pad);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(curX, 4); ctx.lineTo(curX, h - 4); ctx.stroke();
    ctx.setLineDash([]);
  }

  return { drawFrame, drawSparkline };
})();
