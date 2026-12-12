
(() => {
  "use strict";

  const KEY = "__pumpSensorNeuralLayer";
  const ROOT = "pumpsensor-neural-visual-layer";
  const CANVAS = "pumpsensor-neural-canvas";

  try {
    window[KEY]?.destroy?.();
  } catch (_) {}

  const root = document.getElementById(ROOT);
  if (!root) return;

  const canvas = root.querySelector("#" + CANVAS);
  const ctx = canvas?.getContext("2d", { alpha: true });
  if (!ctx) return;

  const reduced = window.matchMedia?.(
    "(prefers-reduced-motion: reduce)"
  ).matches ?? false;

  let w = 0, h = 0, dpr = 1;
  let raf = 0, dead = false, last = 0;

  const nodes = [];
  const particles = [];

  const rand = (a, b) => a + Math.random() * (b - a);

  function resize() {
    w = Math.max(1, window.innerWidth);
    h = Math.max(1, window.innerHeight);
    dpr = Math.min(window.devicePixelRatio || 1, 1.5);

    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    nodes.length = 0;
    particles.length = 0;

    for (let i = 0; i < 34; i++) {
      nodes.push({
        x: rand(0, w),
        y: rand(0, h),
        phase: rand(0, Math.PI * 2),
        r: rand(1.4, 2.5),
        drift: rand(.12, .35)
      });
    }

    for (let i = 0; i < 24; i++) {
      particles.push({
        a: i % nodes.length,
        b: (i + 7) % nodes.length,
        t: rand(0, 1),
        speed: rand(.0007, .0016)
      });
    }
  }

  function draw(ts) {
    if (dead) return;

    if (!reduced && ts - last < 33) {
      raf = requestAnimationFrame(draw);
      return;
    }

    const dt = Math.min(ts - (last || ts), 48);
    last = ts;

    ctx.clearRect(0, 0, w, h);

    const horizon = h * .42;

    // Perspective grid.
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(68,177,235,.09)";

    for (let i = 0; i < 12; i++) {
      const y = horizon + Math.pow(i / 11, 1.7) * h * .65;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(w / 2 + i * 12, horizon);
      ctx.lineTo(w / 2 + i * w * .12, h);
      ctx.stroke();
    }

    // Slowly moving nodes.
    if (!reduced) {
      nodes.forEach(n => {
        n.x += Math.sin(ts * .00018 + n.phase) * n.drift * dt / 16;
        n.y += Math.cos(ts * .00015 + n.phase) * n.drift * dt / 16;

        if (n.x < 0) n.x = w;
        if (n.x > w) n.x = 0;
        if (n.y < 0) n.y = h;
        if (n.y > h) n.y = 0;
      });
    }

    // Connecting lines.
    for (let i = 0; i < nodes.length; i++) {
      let links = 0;

      for (let j = i + 1; j < nodes.length && links < 4; j++) {
        const a = nodes[i];
        const b = nodes[j];

        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const distance = Math.hypot(dx, dy);

        if (distance < 190) {
          const alpha = (1 - distance / 190) * .32;

          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = `rgba(65,177,238,${alpha})`;
          ctx.stroke();

          links++;
        }
      }
    }

    // Moving light particles.
    if (!reduced) {
      particles.forEach(p => {
        p.t += p.speed * dt;

        if (p.t >= 1) {
          p.t = 0;
          p.a = p.b;
          p.b = (p.b + 7) % nodes.length;
        }

        const a = nodes[p.a];
        const b = nodes[p.b];

        const x = a.x + (b.x - a.x) * p.t;
        const y = a.y + (b.y - a.y) * p.t;

        ctx.beginPath();
        ctx.arc(x, y, 2, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(91,222,255,.95)";
        ctx.shadowColor = "#37beff";
        ctx.shadowBlur = 12;
        ctx.fill();
        ctx.shadowBlur = 0;
      });
    }

    // Glowing nodes.
    nodes.forEach(n => {
      const pulse = reduced
        ? 0
        : (Math.sin(ts * .0012 + n.phase) + 1) * .5;

      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + pulse, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(87,207,255,${.65 + pulse * .3})`;
      ctx.shadowColor = "#25a4ff";
      ctx.shadowBlur = reduced ? 3 : 8 + pulse * 9;
      ctx.fill();
      ctx.shadowBlur = 0;
    });

    if (!reduced) {
      raf = requestAnimationFrame(draw);
    }
  }

  function destroy() {
    if (dead) return;

    dead = true;

    if (raf) cancelAnimationFrame(raf);

    window.removeEventListener("resize", resize);

    try {
      ctx.clearRect(0, 0, w, h);
    } catch (_) {}

    if (window[KEY] === instance) {
      delete window[KEY];
    }
  }

  const instance = { destroy };
  window[KEY] = instance;

  window.addEventListener("resize", resize, { passive: true });

  resize();
  draw(16);
})();
