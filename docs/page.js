(() => {
  const D = JSON.parse(document.getElementById("data").textContent), $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const COLOR = {keys: "#6F7F95", strings: "#6F8A78", winds: "#B08A4E", perc: "#A9786A", other: "#8A6E8C"};
  let now = null;                                   // 一次只有一個東西出聲
  const only = m => { if (now && now !== m) now.pause(); now = m; };
  const fit = (cv, h) => { const w = cv.clientWidth, r = Math.min(3, devicePixelRatio || 1); cv.width = w * r; cv.height = h * r; cv.style.height = h + "px"; const g = cv.getContext("2d"); g.scale(r, r); return [g, w]; };
  const font = px => `${px}px Hanken, "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif`;
  const watch = (au, draw) => { const tick = () => { draw(); if (!au.paused) requestAnimationFrame(tick); }; au.addEventListener("play", tick); au.addEventListener("pause", draw); au.addEventListener("seeked", draw); };

  // 開頭那首歌：真的音符，點哪裡就從哪裡播
  const song = $("#song"), sa = $("#song-audio"), sb = $("#song-play");
  if (song) {
    const S = D.song, RUL = 30, LANE = 46;
    const draw = () => {
      const [g, w] = fit(song, RUL + S.tracks.length * LANE + 8), small = w < 640, L = small ? 0 : 158, x = t => L + t / S.length * (w - L);
      g.font = font(13); g.textBaseline = "middle";
      S.sections.forEach((s, i) => { g.strokeStyle = "#DDCFBC"; g.beginPath(); g.moveTo(x(s.a) + .5, 0); g.lineTo(x(s.a) + .5, 999); g.stroke(); g.fillStyle = "#5C5048";
        g.save(); g.beginPath(); g.rect(x(s.a), 0, x(s.b) - x(s.a) - 4, RUL); g.clip(); g.fillText(s.name, x(s.a) + 8, RUL / 2 + 1); g.restore(); });
      S.tracks.forEach((t, i) => {
        const y = RUL + i * LANE, c = COLOR[t.group] || COLOR.other;
        if (!small) { g.fillStyle = c; g.fillRect(0, y + 4, 3, LANE - 8); g.fillStyle = "#2E2723"; g.fillText(t.name, 16, y + LANE / 2); }
        const lo = Math.min(...t.notes.map(n => n[2])), hi = Math.max(...t.notes.map(n => n[2]), lo + 6);
        for (const s of S.sections) if (t.notes.some(n => n[0] >= s.a - .02 && n[0] < s.b - .02)) { g.fillStyle = c + "2B"; g.beginPath(); g.roundRect(x(s.a) + 2, y + 3, x(s.b) - x(s.a) - 4, LANE - 6, 6); g.fill(); }
        g.fillStyle = c; for (const n of t.notes) g.fillRect(x(n[0]), y + LANE - 11 - (n[2] - lo) / (hi - lo) * (LANE - 22), Math.max(1.6, x(n[1]) - x(n[0]) - .6), 2.6);
      });
      if (sa.currentTime > 0) { g.fillStyle = "#8E4F55"; g.fillRect(x(Math.min(S.length, sa.currentTime)) - 1, 0, 2, 999); }
    };
    draw(); addEventListener("resize", draw); document.fonts && document.fonts.ready.then(draw); watch(sa, draw);
    song.addEventListener("click", e => { const w = song.clientWidth, L = w < 640 ? 0 : 158; if (e.offsetX < L) return; sa.currentTime = (e.offsetX - L) / (w - L) * S.length; only(sa); sa.play(); });
    const press = () => { if (sa.paused) { only(sa); sa.play(); } else sa.pause(); };
    sb.addEventListener("click", press);
    const face = () => { sb.classList.toggle("on", !sa.paused); sb.setAttribute("aria-label", sa.paused ? sb.dataset.play : sb.dataset.stop); };
    sa.addEventListener("play", face); sa.addEventListener("pause", face); sa.addEventListener("ended", () => { sa.currentTime = 0; draw(); });
  }

  // 自己比比看：同樣幾小節，四個版本的音和聲音
  const roll = $("#roll"), ra = $("#roll-audio"), rb = $("#roll-play");
  if (roll) {
    const T = D.takes, tint = COLOR[T.group] || COLOR.other; let k = 0;
    const all = T.list.flatMap(v => v.notes.map(n => n[2])), lo = Math.min(...all) - 2, hi = Math.max(...all) + 2;
    const draw = () => {
      const RUL = 26, H = Math.min(300, Math.max(210, (hi - lo + 1) * 9)), [g, w] = fit(roll, RUL + H + 34), x = t => t / T.length * w, rh = H / (hi - lo + 1), v = T.list[k];
      for (let p = lo; p <= hi; p++) if ([1, 3, 6, 8, 10].includes(p % 12)) { g.fillStyle = "#F3ECE1"; g.fillRect(0, RUL + (hi - p) * rh, w, rh); }
      g.fillStyle = "#EFE6D9"; g.fillRect(0, 0, w, RUL); g.fillStyle = "#8E4F5518"; g.fillRect(x(T.asked[0]), 0, x(T.asked[1]) - x(T.asked[0]), RUL + H);
      g.font = font(12.5); g.textBaseline = "middle"; T.bars.forEach(b => { g.fillStyle = "#CFBFAB"; g.fillRect(x(b[0]), 0, 1, RUL + H + 34); g.fillStyle = "#5C5048"; g.fillText(b[1], x(b[0]) + 6, RUL / 2 + 1); });
      for (const n of v.notes) { const y = RUL + (hi - n[2]) * rh; g.fillStyle = n[4] ? tint : tint + "D0"; g.fillRect(x(n[0]), y, Math.max(3, x(n[1]) - x(n[0]) - 1), rh - 1); if (n[4]) { g.fillStyle = "#8E4F55"; g.fillRect(x(n[0]), y, 3, rh - 1); } g.fillStyle = tint; const h = n[3] / 127 * 28; g.fillRect(x(n[0]), RUL + H + 32 - h, 2, h); }
      if (ra.currentTime > 0) { g.fillStyle = "#8E4F55"; g.fillRect(x(Math.min(T.length, ra.currentTime)) - 1, 0, 2, 999); }
    };
    const tabs = $$(".tabs button"), pick = (i, go) => { k = i; tabs.forEach((b, j) => b.setAttribute("aria-pressed", j === i)); $("#roll-said").textContent = T.list[i].said; ra.src = T.list[i].audio; draw(); if (go) { only(ra); ra.play(); } };
    tabs.forEach((b, i) => b.addEventListener("click", () => pick(i, true)));
    rb.addEventListener("click", () => { if (ra.paused) { only(ra); ra.play(); } else ra.pause(); });
    const face = () => { rb.classList.toggle("on", !ra.paused); rb.setAttribute("aria-label", ra.paused ? rb.dataset.play : rb.dataset.stop); };
    ra.addEventListener("play", face); ra.addEventListener("pause", face); ra.addEventListener("ended", () => { ra.currentTime = 0; draw(); });
    watch(ra, draw); pick(0, false); addEventListener("resize", draw);
  }

  // 影片：按了才播
  $$(".clip").forEach(c => { const v = $("video", c), b = $("button", c); b.addEventListener("click", () => { c.classList.add("on"); v.controls = true; $$("video").forEach(o => o !== v && o.pause()); v.play(); v.focus(); }); });

  // 小節尺上的直線跟著閱讀走
  const ruler = $(".ruler"), head = $(".head"), links = $$(".ruler a"), secs = links.map(a => document.getElementById(a.hash.slice(1)));
  let last = -1, busy = false;
  const move = () => {
    busy = false; const y = scrollY + innerHeight * .35, tops = secs.map(s => s.offsetTop), end = document.documentElement.scrollHeight - innerHeight * .65;
    let i = -1; tops.forEach((t, j) => { if (y >= t) i = j; });
    if (i < 0) { head.style.transform = "translateX(-4px)"; } else { const a = tops[i], b = tops[i + 1] ?? end, l = links[i]; head.style.transform = `translateX(${l.offsetLeft + l.offsetWidth * Math.min(1, (y - a) / Math.max(1, b - a))}px)`; }
    if (i !== last) { links.forEach((l, j) => j === i ? l.setAttribute("aria-current", "true") : l.removeAttribute("aria-current")); if (i >= 0 && ruler.scrollWidth > ruler.clientWidth) ruler.scrollTo({left: links[i].offsetLeft - 40}); last = i; }
  };
  addEventListener("scroll", () => { if (!busy) { busy = true; requestAnimationFrame(move); } }, {passive: true}); addEventListener("resize", move); move();
})();
