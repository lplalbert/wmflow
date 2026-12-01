/* wmflow 竞赛站 · 浏览器端 LSB 水印演示
   与引擎同一套研究闭环：嵌入 → 攻击 → 提取 → 评测 */

(function () {
  "use strict";

  var SIZE = 256;
  var N_BITS = 64;
  var STRIDE = Math.floor((SIZE * SIZE * 3) / N_BITS);

  var state = {
    cover: null,      // ImageData 256x256
    sampleIdx: 0,
    attack: "none",
    msg: "wmflow!",
  };

  var $ = function (id) { return document.getElementById(id); };
  var coversEl = $("covers");
  var canvas = {
    cover: $("cvCover"),
    embed: $("cvEmbed"),
    attack: $("cvAttack"),
  };
  var ctx = {
    cover: canvas.cover.getContext("2d"),
    embed: canvas.embed.getContext("2d"),
    attack: canvas.attack.getContext("2d"),
  };
  var ATTACK_NAMES = {
    none: "攻击后（无攻击）",
    noise: "攻击后（高斯噪声）",
    jpeg: "攻击后（JPEG q75）",
    crop: "攻击后（裁剪缩放）",
    blur: "攻击后（高斯模糊）",
  };

  /* ---------- 载体图 ---------- */

  function sample(i) {
    var c = document.createElement("canvas");
    c.width = c.height = SIZE;
    var g = c.getContext("2d");
    var palettes = [
      ["#123b6d", "#0a1420", "#4da3ff", "#ff8a4d"],
      ["#0d2a1d", "#0a1420", "#3fb950", "#e6edf3"],
      ["#3b1d4d", "#12151b", "#b06ef7", "#4da3ff"],
      ["#4d2410", "#12151b", "#ff8a4d", "#f7d774"],
    ];
    var p = palettes[i % palettes.length];
    var grad = g.createLinearGradient(0, 0, SIZE, SIZE);
    grad.addColorStop(0, p[0]);
    grad.addColorStop(1, p[1]);
    g.fillStyle = grad;
    g.fillRect(0, 0, SIZE, SIZE);

    g.globalAlpha = 0.9;
    if (i === 0) {
      for (var k = 0; k < 7; k++) {
        g.beginPath();
        g.arc(30 + k * 34, 40 + (k % 3) * 60, 26 + k * 3, 0, Math.PI * 2);
        g.fillStyle = p[k % 2 ? 2 : 3];
        g.fill();
      }
    } else if (i === 1) {
      var s = 32;
      for (var y = 0; y < SIZE; y += s) {
        for (var x = 0; x < SIZE; x += s) {
          g.fillStyle = ((x + y) / s) % 2 ? p[2] : p[3];
          g.fillRect(x, y, s, s);
        }
      }
    } else if (i === 2) {
      var rg = g.createRadialGradient(SIZE / 2, SIZE / 2, 8, SIZE / 2, SIZE / 2, SIZE * 0.7);
      rg.addColorStop(0, p[3]);
      rg.addColorStop(0.4, p[2]);
      rg.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = rg;
      g.fillRect(0, 0, SIZE, SIZE);
    } else {
      for (var m = 0; m < 5; m++) {
        g.beginPath();
        g.moveTo(0, 60 + m * 38);
        for (var x2 = 0; x2 <= SIZE; x2 += 32) {
          g.lineTo(x2, 60 + m * 38 + Math.sin(x2 / 40 + m) * 26);
        }
        g.lineTo(SIZE, SIZE);
        g.lineTo(0, SIZE);
        g.closePath();
        g.fillStyle = p[2 + (m % 2)];
        g.globalAlpha = 0.75;
        g.fill();
        g.globalAlpha = 0.9;
      }
    }
    g.globalAlpha = 1;
    return c.getContext("2d").getImageData(0, 0, SIZE, SIZE);
  }

  function renderCovers() {
    coversEl.textContent = "";
    for (var i = 0; i < 4; i++) {
      var thumb = document.createElement("canvas");
      thumb.width = thumb.height = SIZE;
      thumb.getContext("2d").putImageData(sample(i), 0, 0);
      thumb.className = i === state.sampleIdx ? "sel" : "";
      thumb.title = "示例图 " + (i + 1);
      thumb.setAttribute("role", "option");
      thumb.setAttribute("aria-selected", i === state.sampleIdx ? "true" : "false");
      (function (idx) {
        thumb.addEventListener("click", function () {
          state.sampleIdx = idx;
          state.cover = sample(idx);
          renderCovers();
          run();
        });
      })(i);
      coversEl.appendChild(thumb);
    }
  }

  $("coverFile").addEventListener("change", function (e) {
    var file = e.target.files && e.target.files[0];
    if (!file) return;
    var img = new Image();
    img.onload = function () {
      var c = document.createElement("canvas");
      c.width = c.height = SIZE;
      var g = c.getContext("2d");
      var side = Math.min(img.width, img.height);
      g.drawImage(img, (img.width - side) / 2, (img.height - side) / 2, side, side, 0, 0, SIZE, SIZE);
      state.cover = g.getImageData(0, 0, SIZE, SIZE);
      renderCovers();
      run();
    };
    img.onerror = function () { alert("图片读取失败，请换一张试试"); };
    img.src = URL.createObjectURL(file);
  });

  /* ---------- 消息编码 ---------- */

  function msgToBits(text) {
    var bits = new Array(N_BITS).fill(0);
    var bytes = [];
    for (var i = 0; i < 8; i++) {
      bytes.push(i < text.length ? text.charCodeAt(i) & 0xff : 0x20);
    }
    for (var b = 0; b < bytes.length && b < N_BITS / 8; b++) {
      for (var j = 0; j < 8; j++) bits[b * 8 + j] = (bytes[b] >> (7 - j)) & 1;
    }
    return bits;
  }

  function bitsToMsg(bits) {
    var bytes = [];
    for (var b = 0; b < N_BITS / 8; b++) {
      var v = 0;
      for (var j = 0; j < 8; j++) v = (v << 1) | bits[b * 8 + j];
      bytes.push(v);
    }
    return bytes;
  }

  /* ---------- 嵌入 / 提取 ---------- */

  function embed(data, bits) {
    var out = new Uint8ClampedArray(data.data);
    for (var i = 0; i < N_BITS; i++) {
      var slot = i * STRIDE;
      var px = Math.floor(slot / 3);
      var ch = slot % 3;
      var off = px * 4 + ch;
      out[off] = (out[off] & 0xfe) | bits[i];
    }
    return new ImageData(new Uint8ClampedArray(out), data.width, data.height);
  }

  function extract(data) {
    var bits = new Array(N_BITS).fill(0);
    for (var i = 0; i < N_BITS; i++) {
      var slot = i * STRIDE;
      var px = Math.floor(slot / 3);
      var ch = slot % 3;
      bits[i] = data.data[px * 4 + ch] & 1;
    }
    return bits;
  }

  /* ---------- 攻击层 ---------- */

  function gauss() {
    var u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function attackNoise(data) {
    var out = new Uint8ClampedArray(data.data);
    for (var i = 0; i < out.length; i += 4) {
      for (var c = 0; c < 3; c++) {
        var v = out[i + c] + gauss() * 25;
        out[i + c] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
    return new ImageData(new Uint8ClampedArray(out), data.width, data.height);
  }

  function attackBlur(data) {
    var src = data.data;
    var out = new Uint8ClampedArray(src);
    var w = data.width, h = data.height;
    for (var pass = 0; pass < 2; pass++) {
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          for (var c = 0; c < 3; c++) {
            var sum = 0, n = 0;
            for (var dy = -1; dy <= 1; dy++) {
              for (var dx = -1; dx <= 1; dx++) {
                var nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                  sum += src[(ny * w + nx) * 4 + c];
                  n++;
                }
              }
            }
            out[(y * w + x) * 4 + c] = sum / n;
          }
        }
      }
      if (pass === 0) src.set(out);
    }
    return new ImageData(new Uint8ClampedArray(out), w, h);
  }

  function attackCrop(data) {
    var c = document.createElement("canvas");
    c.width = c.height = SIZE;
    var g = c.getContext("2d");
    g.putImageData(data, 0, 0);
    var m = SIZE * 0.12;
    g.drawImage(c, m, m, SIZE - 2 * m, SIZE - 2 * m, 0, 0, SIZE, SIZE);
    return g.getImageData(0, 0, SIZE, SIZE);
  }

  function attackJpeg(data) {
    return new Promise(function (resolve) {
      var c = document.createElement("canvas");
      c.width = c.height = SIZE;
      var g = c.getContext("2d");
      g.putImageData(data, 0, 0);
      var img = new Image();
      img.onload = function () {
        var g2 = c.getContext("2d");
        g2.drawImage(img, 0, 0);
        resolve(g2.getImageData(0, 0, SIZE, SIZE));
      };
      img.onerror = function () { resolve(data); };
      img.src = c.toDataURL("image/jpeg", 0.75);
    });
  }

  var attacks = {
    none: function (d) { return d; },
    noise: attackNoise,
    blur: attackBlur,
    crop: attackCrop,
    jpeg: attackJpeg,
  };

  /* ---------- 评测 ---------- */

  function psnr(a, b) {
    var mse = 0;
    for (var i = 0; i < a.data.length; i += 4) {
      for (var c = 0; c < 3; c++) {
        var d = a.data[i + c] - b.data[i + c];
        mse += d * d;
      }
    }
    mse /= a.data.length / 4 * 3;
    if (mse === 0) return Infinity;
    return 10 * Math.log10((255 * 255) / mse);
  }

  function fmt(x, digits) {
    return x === Infinity ? "∞" : x.toFixed(digits === undefined ? 2 : digits);
  }

  /* ---------- 主流程 ---------- */

  function putImageDataSafe(c, d) {
    c.getContext("2d").putImageData(d, 0, 0);
  }

  function run() {
    var bits = msgToBits(state.msg);
    var embedded = embed(state.cover, bits);
    var attacked = attacks[state.attack](embedded);

    putImageDataSafe(canvas.cover, state.cover);
    putImageDataSafe(canvas.embed, embedded);
    $("attackName").textContent = ATTACK_NAMES[state.attack];

    Promise.resolve(attacked).then(function (atkData) {
      putImageDataSafe(canvas.attack, atkData);
      var got = extract(atkData);
      var errs = 0;
      for (var i = 0; i < N_BITS; i++) if (got[i] !== bits[i]) errs++;
      var ber = errs / N_BITS;

      $("mBer").textContent = ber.toFixed(3);
      $("mBer").style.color = ber === 0 ? "var(--ok)" : ber < 0.2 ? "var(--hi)" : "var(--bad)";
      $("mBits").textContent = errs + " / 64";
      $("mPsnr").textContent = fmt(psnr(state.cover, embedded)) + "";
      $("mPsnrAtk").textContent = fmt(psnr(state.cover, atkData));

      var grid = $("bitgrid");
      grid.textContent = "";
      for (var k = 0; k < N_BITS; k++) {
        var cell = document.createElement("i");
        cell.className = got[k] === bits[k] ? "ok" : "bad";
        grid.appendChild(cell);
      }

      var bytes = bitsToMsg(got);
      var nChars = Math.min(8, Math.max(0, state.msg.length));
      var extEl = $("extractedText");
      extEl.textContent = "";
      for (var b = 0; b < nChars; b++) {
        var ch = bytes[b] >= 32 && bytes[b] < 127 ? String.fromCharCode(bytes[b]) : "·";
        var span = document.createElement("span");
        span.textContent = ch;
        var byteOk = true;
        for (var j = 0; j < 8; j++) if (got[b * 8 + j] !== bits[b * 8 + j]) byteOk = false;
        if (!byteOk) span.className = "bad-char";
        extEl.appendChild(span);
      }
    });
  }

  /* ---------- 事件 ---------- */

  $("msg").addEventListener("input", function (e) {
    state.msg = e.target.value;
    run();
  });

  $("attacks").addEventListener("click", function (e) {
    var btn = e.target.closest("button[data-attack]");
    if (!btn) return;
    state.attack = btn.dataset.attack;
    Array.prototype.forEach.call($("attacks").children, function (b) {
      b.classList.toggle("active", b === btn);
    });
    run();
  });

  $("run").addEventListener("click", run);

  /* ---------- 启动 ---------- */

  state.cover = sample(0);
  renderCovers();
  run();
})();
