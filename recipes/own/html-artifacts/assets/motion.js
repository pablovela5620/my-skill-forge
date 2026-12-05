/* Animated figures and media tabs for HTML artifacts (references/animated-diagrams.md). Paste inline at the end of
   <body>, after the markup. Taken from an architecture-explainer reference page and the public SOG page. */
(() => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const saveData = !!(navigator.connection && navigator.connection.saveData);

  // 1. Figures: .viz gets .play once (at 20 % visible, or 40 % of the screen for a tall figure) and .paused while
  //    off screen. Under reduced motion every figure plays at once; motion.css then shows its final state.
  const figs = [...document.querySelectorAll(".viz")];
  if (reduced || !("IntersectionObserver" in window)) figs.forEach((f) => f.classList.add("play"));
  else {
    const io = new IntersectionObserver((es) => es.forEach((e) => {
      e.target.classList.toggle("paused", !e.isIntersecting);
      if (e.intersectionRatio >= 0.2 || e.intersectionRect.height > innerHeight * 0.4) e.target.classList.add("play");
    }), { threshold: [0, 0.05, 0.2] });
    figs.forEach((f) => io.observe(f));
  }
  // Replay: a button with data-replay inside a .viz restarts its one-shot build.
  document.querySelectorAll(".viz [data-replay]").forEach((b) => b.addEventListener("click", () => {
    const f = b.closest(".viz"); f.classList.remove("play"); void f.getBoundingClientRect(); f.classList.add("play");
  }));

  // 2. Videos: data-autoplay videos play muted and looped only while on screen and in a visible tab; never under
  //    reduced motion or Save-Data (then the reader presses play). It never raises preload: only play() on an on-screen
  //    video loads one, so the markup sets preload="none" (references/animated-diagrams.md).
  const vids = [...document.querySelectorAll("video[data-autoplay]")];
  const may = !reduced && !saveData;
  const seen = new Map();
  const sync = (v) => {
    if (may && seen.get(v) && !v.closest("[hidden]")) { v.muted = true; v.play().catch(() => {}); }
    else if (!v.paused) v.pause();
  };
  vids.forEach((v) => {
    v.muted = true; v.loop = true; v.playsInline = true;
    if (!may) { v.preload = "none"; v.controls = true; }
  });
  if ("IntersectionObserver" in window) {
    const vio = new IntersectionObserver((es) => es.forEach((e) => { seen.set(e.target, e.isIntersecting); sync(e.target); }), { threshold: 0.25 });
    vids.forEach((v) => vio.observe(v));
  } else vids.forEach((v) => { seen.set(v, true); sync(v); });

  // 3. Media tabs (ARIA tabs). A tab with data-hash="live" opens from #live; opening a tab loads nothing heavy: the
  //    live viewer starts only from its own Load button.
  document.querySelectorAll(".rr-tablist").forEach((list) => {
    const tabs = [...list.querySelectorAll("[role=tab]")];
    const select = (tab, focus) => {
      tabs.forEach((t) => {
        const on = t === tab;
        t.setAttribute("aria-selected", on ? "true" : "false");
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
      });
      vids.forEach(sync);
      if (focus) tab.focus();
      const h = tab.dataset.hash ? "#" + tab.dataset.hash : "";
      if (location.hash !== h && (h || tabs.some((t) => "#" + t.dataset.hash === location.hash)))
        history.replaceState(null, "", h || location.pathname + location.search);
    };
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => select(t, false));
      t.addEventListener("keydown", (e) => {
        const j = { ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key];
        if (j !== undefined) { e.preventDefault(); select(tabs[j], true); }
      });
    });
    const fromHash = () => { const t = tabs.find((t) => t.dataset.hash && "#" + t.dataset.hash === location.hash); if (t) select(t, false); };
    fromHash(); addEventListener("hashchange", fromHash);
  });
})();
