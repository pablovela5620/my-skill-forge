/* Click-to-enlarge for HTML artifacts (references/animated-diagrams.md, "Lightbox"). Paste inline at the end of
   <body>, with assets/lightbox.css in <style>. Wires itself: every <figure> <img> (outside a link or .rr-embed) and
   every element with data-zoom (a card, an SVG chart) opens in a native <dialog>. Opt out with data-no-zoom.
   Full resolution: data-full="<url>" on the <img>; it loads only when the lightbox opens. */
(() => {
  const ICON = '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M16 4l4 0l0 4"/><path d="M14 10l6 -6"/><path d="M8 20l-4 0l0 -4"/><path d="M4 20l6 -6"/><path d="M16 20l4 0l0 -4"/><path d="M14 14l6 6"/><path d="M8 4l-4 0l0 4"/><path d="M4 4l6 6"/></svg>';
  const btn = (cls, label, path) => `<button type="button" class="${cls}" aria-label="${label}"><svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${path}</svg></button>`;

  // 1. Triggers: wrap each item in a focusable button with an expand icon.
  const items = [...document.querySelectorAll("figure img, [data-zoom]")].filter((el) =>
    !el.closest("a, .rr-embed, [data-no-zoom], dialog") && !(el.matches("img") && el.closest("[data-zoom]")));
  if (!items.length) return;
  // An <img> is wrapped in a <button>; a data-zoom element (it may hold links or a caption) becomes the trigger itself.
  const targets = [];
  const triggers = items.map((el) => {
    const name = el.getAttribute("alt") || el.getAttribute("aria-label") || el.closest("figure")?.querySelector("figcaption")?.textContent.trim().slice(0, 80) || "picture";
    let t = el;
    if (el.matches("img")) { t = document.createElement("button"); t.type = "button"; t.className = "rr-zoom"; el.replaceWith(t); t.append(el); }
    else {
      t.classList.add("rr-zoomable"); t.tabIndex = 0; t.setAttribute("role", "button");
      t.addEventListener("keydown", (e) => { if (e.target === t && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); t.click(); } });
    }
    t.setAttribute("aria-label", "Enlarge: " + name);
    t.insertAdjacentHTML("beforeend", '<span class="rr-zoom-i" aria-hidden="true">' + ICON + "</span>");
    targets.push(el);
    return t;
  });

  // 2. One dialog for the page.
  const dlg = document.createElement("dialog");
  dlg.className = "rr-lb"; dlg.setAttribute("aria-label", "Enlarged picture");
  dlg.innerHTML = '<figure class="rr-lb-fig"><div class="rr-lb-media"></div><figcaption class="rr-lb-cap"></figcaption></figure>'
    + btn("rr-lb-x", "Close", '<path d="M18 6l-12 12"/><path d="M6 6l12 12"/>')
    + btn("rr-lb-prev", "Previous picture", '<path d="M15 6l-6 6l6 6"/>')
    + btn("rr-lb-next", "Next picture", '<path d="M9 6l6 6l-6 6"/>')
    + '<p class="rr-lb-n" aria-live="polite"></p>';
  document.body.append(dlg);
  const media = dlg.querySelector(".rr-lb-media"), cap = dlg.querySelector(".rr-lb-cap"), count = dlg.querySelector(".rr-lb-n");
  let cur = 0, opener = null;

  const show = (i) => {
    cur = (i + triggers.length) % triggers.length;
    const el = targets[cur];
    media.textContent = "";
    if (el.matches("img")) {
      const im = new Image();
      im.alt = el.alt; im.src = el.dataset.full || el.currentSrc || el.src;   // full resolution, loaded now
      media.append(im);
    } else {
      const c = el.cloneNode(true);
      c.querySelectorAll(".rr-zoom-i, figcaption").forEach((n) => n.remove());   // the caption shows below instead
      c.removeAttribute("role"); c.removeAttribute("tabindex"); c.classList.remove("rr-zoomable");
      media.append(c);
    }
    const fig = el.matches("figure") ? el : triggers[cur].closest("figure");
    const fc = fig?.querySelector(":scope > figcaption");
    cap.innerHTML = fc ? fc.innerHTML : ""; cap.hidden = !fc;
    count.textContent = triggers.length > 1 ? cur + 1 + " / " + triggers.length : "";
    dlg.classList.toggle("one", triggers.length < 2);
  };
  triggers.forEach((b, i) => b.addEventListener("click", (e) => {
    if (e.target.closest("a, button:not(.rr-zoom), input, select, summary")) return;   // a link inside a card still works
    opener = b; show(i); dlg.showModal(); dlg.querySelector(".rr-lb-x").focus(); }));
  dlg.addEventListener("close", () => { media.textContent = ""; opener?.focus(); });   // focus returns to the trigger
  dlg.querySelector(".rr-lb-x").addEventListener("click", () => dlg.close());
  dlg.querySelector(".rr-lb-prev").addEventListener("click", () => show(cur - 1));
  dlg.querySelector(".rr-lb-next").addEventListener("click", () => show(cur + 1));
  let swiped = false;
  dlg.addEventListener("click", (e) => { if (swiped) { swiped = false; return; } if (e.target === dlg || e.target === media || e.target.classList.contains("rr-lb-fig")) dlg.close(); });  // click outside
  dlg.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { e.preventDefault(); show(cur + 1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); show(cur - 1); }
  });   // Esc closes a modal <dialog> natively
  let x0 = null;
  dlg.addEventListener("pointerdown", (e) => { x0 = e.clientX; });
  dlg.addEventListener("pointerup", (e) => {
    if (x0 === null) return; const dx = e.clientX - x0; x0 = null;
    if (Math.abs(dx) > 50 && triggers.length > 1) { swiped = true; show(cur + (dx < 0 ? 1 : -1)); }   // swipe
  });
})();
