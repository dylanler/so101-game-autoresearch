// Asset loader for authentic MuJoCo tabletop plate and recorded replay index.
window.ArenaAssets = (() => {
  async function loadManifest() {
    const resp = await fetch("assets/manifest.json");
    if (!resp.ok) throw new Error("Failed to load assets/manifest.json");
    const manifest = await resp.json();
    const plate = new Image();
    await new Promise((resolve, reject) => {
      plate.onload = resolve;
      plate.onerror = reject;
      plate.src = manifest.plate;
    });
    return { manifest, plate };
  }

  async function loadReplayIndex() {
    try {
      const resp = await fetch("replays/index.json");
      if (!resp.ok) return [];
      return await resp.json();
    } catch {
      return [];
    }
  }

  async function loadReplay(path) {
    const resp = await fetch(path);
    if (!resp.ok) throw new Error(`Failed to load replay ${path}`);
    return await resp.json();
  }

  return { loadManifest, loadReplayIndex, loadReplay };
})();
