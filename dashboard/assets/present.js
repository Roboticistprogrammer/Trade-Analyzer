(function () {
  var ring = document.getElementById('ring');
  var tip = document.getElementById('tip');
  var canvas = document.getElementById('ink');
  var ctx = canvas.getContext('2d');

  // amber ring follows the mouse
  window.addEventListener('mousemove', function (e) {
    ring.style.opacity = 1;
    ring.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px)';
    var t = e.target.closest && e.target.closest('[data-tip]');
    if (t) {
      tip.textContent = t.getAttribute('data-tip');
      tip.style.display = 'block';
      tip.style.left = Math.min(e.clientX + 16, window.innerWidth - tip.offsetWidth - 8) + 'px';
      tip.style.top = (e.clientY + 18) + 'px';
    } else { tip.style.display = 'none'; }
  });
  document.addEventListener('mouseleave', function () { ring.style.opacity = 0; tip.style.display = 'none'; });

  // shift + drag draws an amber line that fades ~2s after release
  var strokes = [], cur = null, FADE = 2000, raf = null;
  function size() { canvas.width = innerWidth; canvas.height = innerHeight; }
  size(); window.addEventListener('resize', function () { size(); fit(); });
  window.addEventListener('mousedown', function (e) {
    if (!e.shiftKey) return;
    e.preventDefault();
    cur = { pts: [[e.clientX, e.clientY]], end: null };
    strokes.push(cur); loop();
  });
  window.addEventListener('mousemove', function (e) { if (cur) cur.pts.push([e.clientX, e.clientY]); });
  window.addEventListener('mouseup', function () { if (cur) { cur.end = performance.now(); cur = null; } });
  function loop() {
    if (raf) return;
    (function frame(now) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      strokes = strokes.filter(function (s) { return s.end === null || now - s.end < FADE; });
      strokes.forEach(function (s) {
        var a = s.end === null ? 1 : 1 - (now - s.end) / FADE;
        ctx.strokeStyle = 'rgba(245,158,11,' + Math.max(a, 0) + ')';
        ctx.lineWidth = 6; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath();
        s.pts.forEach(function (p, i) { i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
        ctx.stroke();
      });
      raf = strokes.length ? requestAnimationFrame(frame) : null;
    })(performance.now());
  }

  // P = one panel at a time, scaled to fill the screen, bottom-right corner kept empty
  // (25% of the width x 30% of the height) for the camera.
  var panels = Array.prototype.slice.call(document.querySelectorAll('.panel'));
  var idx = 0, on = false;
  function fit() {
    if (!on || !panels.length) return;
    var el = panels[idx];
    panels.forEach(function (p) { p.classList.toggle('cur', p === el); });
    el.style.transform = 'none';
    var w = el.offsetWidth, h = el.offsetHeight, W = innerWidth, H = innerHeight;
    var a = { s: Math.min(W / w, 0.7 * H / h), bw: W, bh: 0.7 * H };      // box above the corner
    var b = { s: Math.min(0.75 * W / w, H / h), bw: 0.75 * W, bh: H };    // box left of the corner
    var best = a.s >= b.s ? a : b, s = Math.min(best.s, 3);
    el.style.left = (best.bw - w * s) / 2 + 'px';
    el.style.top = (best.bh - h * s) / 2 + 'px';
    el.style.transform = 'scale(' + s + ')';
  }
  function setPresent(v) {
    on = v;
    document.body.classList.toggle('presenting', on);
    if (on) fit(); else panels.forEach(function (p) { p.classList.remove('cur'); p.style.cssText = ''; });
  }
  window.addEventListener('keydown', function (e) {
    if (e.key === 'p' || e.key === 'P') setPresent(!on);
    else if (!on) return;
    else if (e.key === 'Escape') setPresent(false);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { idx = Math.min(idx + 1, panels.length - 1); fit(); }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { idx = Math.max(idx - 1, 0); fit(); }
  });
})();
