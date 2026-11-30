/* Vivid Medi – sunlit map of Australia for the sign-in page. Canvas only; no network. */
function VMMap() {
  var K = Math.cos(26 * Math.PI / 180), LON0 = 112.2, LAT0 = -9.4, GW = 38.2, GH = 35.4;
  var polys = [
    [[114.15,-21.8],[114.3,-22.4],[114.6,-22.1],[114.8,-21.7],[115.1,-21.6],[115.5,-21.4],[116.0,-21.0],[116.7,-20.6],[117.2,-20.6],[117.9,-20.6],[118.6,-20.3],[119.1,-20.0],[119.8,-19.95],[120.4,-19.7],[121.0,-19.4],[121.5,-18.7],[122.2,-17.95],[122.4,-17.2],[122.95,-16.4],[123.2,-16.9],[123.55,-17.45],[123.8,-16.8],[124.0,-16.3],[124.5,-16.2],[124.4,-15.6],[124.9,-15.2],[125.2,-14.7],[125.8,-14.4],[126.1,-13.95],[126.6,-13.9],[126.95,-13.75],[127.4,-14.0],[127.9,-14.5],[128.1,-14.9],[128.1,-15.45],[128.35,-14.85],[128.8,-14.85],[129.3,-14.9],[129.6,-14.5],[129.7,-14.0],[129.9,-13.6],[130.1,-13.2],[130.25,-12.8],[130.85,-12.45],[131.3,-12.1],[131.95,-12.25],[132.6,-12.05],[132.4,-11.6],[131.8,-11.35],[132.15,-11.15],[132.6,-11.4],[133.1,-11.6],[133.9,-11.85],[134.4,-12.05],[135.0,-12.25],[135.6,-12.1],[136.0,-12.0],[136.6,-11.95],[136.8,-12.15],[136.97,-12.33],[136.75,-12.75],[136.3,-13.1],[135.9,-13.2],[135.6,-13.8],[135.5,-14.75],[135.95,-15.3],[136.4,-15.6],[136.8,-15.9],[137.3,-16.1],[137.8,-16.4],[138.3,-16.75],[138.9,-17.0],[139.3,-17.35],[139.9,-17.55],[140.5,-17.6],[140.83,-17.48],[141.15,-17.0],[141.35,-16.4],[141.45,-15.7],[141.55,-15.0],[141.6,-14.2],[141.55,-13.6],[141.7,-13.0],[141.85,-12.6],[141.95,-12.1],[142.1,-11.6],[142.15,-11.1],[142.45,-10.7],[142.8,-10.95],[142.95,-11.5],[143.1,-12.0],[143.2,-12.4],[143.35,-12.9],[143.5,-13.6],[143.6,-14.1],[143.9,-14.4],[144.1,-14.45],[144.45,-14.25],[144.9,-14.6],[145.3,-15.0],[145.25,-15.47],[145.4,-16.0],[145.45,-16.5],[145.78,-16.92],[145.95,-17.5],[146.1,-18.0],[146.25,-18.5],[146.3,-18.9],[146.82,-19.26],[147.75,-19.7],[148.25,-20.0],[148.8,-20.25],[148.95,-20.6],[149.2,-21.15],[149.55,-21.7],[149.9,-22.1],[150.3,-22.35],[150.75,-22.6],[150.8,-23.15],[150.9,-23.55],[151.3,-23.85],[151.9,-24.3],[152.15,-24.7],[152.45,-24.85],[152.85,-25.25],[153.0,-24.95],[153.2,-24.7],[153.35,-25.4],[153.18,-25.93],[153.1,-26.4],[153.15,-26.8],[153.45,-27.4],[153.55,-28.0],[153.55,-28.17],[153.64,-28.64],[153.55,-29.0],[153.35,-29.5],[153.3,-29.95],[153.15,-30.3],[153.05,-30.85],[152.92,-31.45],[152.75,-31.9],[152.55,-32.25],[152.2,-32.7],[151.8,-32.95],[151.5,-33.35],[151.28,-33.85],[151.15,-34.2],[150.9,-34.45],[150.75,-34.85],[150.75,-35.1],[150.45,-35.5],[150.2,-35.75],[150.1,-36.3],[150.0,-36.8],[149.95,-37.1],[149.98,-37.5],[149.5,-37.75],[148.8,-37.8],[148.2,-37.85],[147.5,-38.1],[147.0,-38.45],[146.55,-38.75],[146.35,-39.1],[146.05,-38.85],[145.6,-38.65],[145.25,-38.5],[144.65,-38.31],[144.85,-38.35],[145.1,-38.15],[145.0,-37.9],[144.9,-37.85],[144.7,-37.95],[144.45,-38.1],[144.6,-38.25],[144.3,-38.35],[143.95,-38.55],[143.5,-38.86],[143.1,-38.65],[142.5,-38.4],[141.6,-38.35],[141.0,-38.05],[140.6,-38.05],[140.0,-37.55],[139.75,-37.15],[139.85,-36.83],[139.5,-36.3],[139.1,-35.75],[138.9,-35.55],[138.6,-35.6],[138.1,-35.6],[138.4,-35.3],[138.5,-34.95],[138.4,-34.5],[138.1,-34.15],[137.9,-34.4],[137.75,-34.8],[137.55,-35.1],[136.85,-35.25],[137.05,-34.9],[137.4,-34.5],[137.5,-34.05],[137.6,-33.6],[137.78,-32.5],[137.55,-33.0],[136.95,-33.7],[136.5,-34.1],[136.2,-34.4],[135.87,-34.72],[135.95,-35.0],[135.6,-34.95],[135.25,-34.6],[135.15,-34.2],[134.9,-33.85],[134.6,-33.4],[134.25,-33.05],[134.2,-32.75],[133.7,-32.15],[133.2,-32.2],[132.6,-31.95],[131.1,-31.5],[130.0,-31.6],[128.9,-31.7],[128.0,-32.0],[127.0,-32.3],[126.0,-32.3],[125.2,-32.65],[124.3,-33.0],[123.9,-33.55],[123.2,-33.95],[121.9,-33.87],[121.0,-33.85],[120.2,-33.95],[119.6,-34.3],[119.0,-34.45],[118.4,-34.85],[117.9,-35.05],[117.3,-35.05],[116.6,-35.0],[116.0,-34.85],[115.14,-34.37],[115.0,-33.95],[115.0,-33.55],[115.35,-33.65],[115.65,-33.3],[115.7,-32.9],[115.7,-32.5],[115.75,-32.2],[115.75,-31.95],[115.65,-31.5],[115.3,-30.95],[115.05,-30.4],[114.98,-29.95],[114.95,-29.4],[114.6,-28.78],[114.4,-28.3],[114.15,-27.7],[113.95,-27.2],[113.65,-26.6],[113.2,-26.15],[113.5,-25.95],[113.9,-26.4],[114.2,-26.3],[114.1,-25.9],[113.65,-25.5],[113.55,-25.15],[113.65,-24.88],[113.45,-24.45],[113.4,-24.2],[113.55,-23.5],[113.77,-23.15],[113.8,-22.6],[113.9,-22.1]],
    [[144.65,-40.7],[145.25,-40.75],[145.9,-41.05],[146.35,-41.15],[146.8,-41.05],[147.3,-40.95],[147.95,-40.75],[148.3,-40.95],[148.3,-41.5],[148.2,-42.0],[148.3,-42.2],[147.95,-42.65],[147.95,-43.05],[147.85,-43.2],[147.3,-43.25],[147.0,-43.55],[146.85,-43.64],[146.3,-43.55],[145.95,-43.35],[145.55,-42.95],[145.2,-42.2],[144.95,-41.9],[144.7,-41.4],[144.65,-41.0]],
    [[130.0,-11.4],[130.4,-11.2],[130.9,-11.3],[131.5,-11.3],[131.55,-11.5],[131.2,-11.85],[130.7,-11.75],[130.3,-11.85],[130.05,-11.75]],
    [[136.35,-13.75],[136.85,-13.75],[136.95,-14.1],[136.55,-14.3],[136.35,-14.1]],
    [[136.55,-35.75],[137.0,-35.65],[137.6,-35.6],[138.1,-35.75],[137.6,-36.05],[137.0,-36.0],[136.6,-35.95]],
    [[147.8,-39.8],[148.3,-39.9],[148.2,-40.3],[147.8,-40.2]],
    [[143.85,-39.65],[144.1,-39.75],[144.05,-40.1],[143.85,-40.05]]
  ];
  var towns = [[115.86,-31.95,3],[151.21,-33.87,3],[144.96,-37.81,3],[153.03,-27.47,3],[138.6,-34.93,3],[147.33,-42.88,2],[130.84,-12.46,2],[149.13,-35.28,2],[153.4,-28.0,2],[151.78,-32.93,2],[146.82,-19.26,2],[145.77,-16.92,2],[144.36,-38.15,2],[150.89,-34.42,2],[153.07,-26.65,2],[151.95,-27.56,1],[143.85,-37.56,1],[144.28,-36.76,1],[147.14,-41.43,1],[149.19,-21.14,1],[150.51,-23.38,1],[152.35,-24.87,1],[147.37,-35.11,1],[146.92,-36.08,1],[148.6,-32.25,1],[150.93,-31.09,1],[149.1,-33.28,1],[142.16,-34.19,1],[141.45,-31.95,1],[137.77,-32.49,1],[135.87,-34.72,1],[140.78,-37.83,1],[133.88,-23.7,1],[132.26,-14.47,1],[134.19,-19.65,1],[136.78,-12.18,1],[139.49,-20.73,1],[144.25,-23.44,1],[141.87,-12.63,1],[142.22,-10.58,1],[122.24,-17.96,1],[128.74,-15.77,1],[118.6,-20.31,1],[116.85,-20.74,1],[114.13,-21.93,1],[113.66,-24.88,1],[114.16,-27.71,1],[114.61,-28.77,1],[121.47,-30.75,1],[121.89,-33.86,1],[117.88,-35.02,1],[115.64,-33.33,1],[115.72,-32.53,1],[119.73,-23.36,1],[123.64,-17.31,1],[134.75,-29.01,1],[133.68,-32.13,1],[145.94,-30.09,1],[146.24,-26.4,1],[148.16,-23.53,1],[153.11,-30.3,1],[152.91,-31.43,1],[151.26,-23.84,1],[145.91,-41.05,1],[145.4,-36.38,1],[142.2,-36.71,1],[142.48,-38.38,1],[150.35,-33.71,1],[152.9,-31.1,1],[149.55,-33.42,1],[146.03,-17.53,1],[148.24,-20.27,1],[151.7,-32.75,1]];
  var lakes = [[137.3,-28.4,1.1,0.7],[137.9,-31.0,0.35,0.9],[135.9,-31.6,0.6,0.3],[139.8,-30.6,0.3,0.6],[128.6,-22.5,0.7,0.45],[122.3,-26.2,0.6,0.2],[121.0,-29.1,0.5,0.3],[119.6,-28.6,0.4,0.25],[131.5,-25.3,0.5,0.15],[136.3,-30.3,0.35,0.25],[143.0,-29.6,0.25,0.3]];
  var ranges = [
    { pts: [[145.3,-15.5],[145.6,-17.8],[146.6,-20.5],[148.4,-23.6],[150.6,-26.8],[151.8,-29.6],[150.4,-32.6],[149.3,-35.6],[147.4,-36.9],[145.2,-37.4],[142.8,-37.2]], w: 1.3, h: 0.9 },
    { pts: [[131.8,-23.65],[133.9,-23.7],[135.6,-23.55]], w: 0.8, h: 0.22 },
    { pts: [[138.2,-30.0],[138.6,-31.6],[138.6,-33.6],[138.5,-35.0]], w: 0.6, h: 0.35 },
    { pts: [[116.2,-22.0],[118.2,-22.6],[120.0,-23.0]], w: 1.2, h: 0.28 },
    { pts: [[125.0,-16.0],[127.0,-17.0],[128.3,-17.6]], w: 1.5, h: 0.4 },
    { pts: [[132.6,-12.6],[134.2,-13.3]], w: 1.1, h: 0.35 },
    { pts: [[129.5,-26.1],[131.6,-26.2]], w: 0.8, h: 0.18 },
    { pts: [[146.0,-41.7],[146.4,-42.6]], w: 0.9, h: 0.8 }
  ];
  function hash(x, y) { var h = (x * 374761393 + y * 668265263) | 0; h = (h ^ (h >>> 13)) * 1274126177 | 0; return ((h ^ (h >>> 16)) >>> 0) / 4294967295; }
  function vnoise(x, y) {
    var xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
    var u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    var a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
  }
  function fbm(x, y, o) { var s = 0, amp = 0.5, f = 1; for (var i = 0; i < o; i++) { s += amp * vnoise(x * f, y * f); f *= 2.03; amp *= 0.5; } return s; }
  function segDist(px, py, a, b) {
    var ax = (a[0] - LON0) * K, ay = LAT0 - a[1], bx = (b[0] - LON0) * K, by = LAT0 - b[1];
    var dx = bx - ax, dy = by - ay, t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)));
    var ex = ax + t * dx - px, ey = ay + t * dy - py; return Math.sqrt(ex * ex + ey * ey);
  }
  function chaikin(p, n) {
    for (var k = 0; k < n; k++) {
      var q = [];
      for (var i = 0; i < p.length; i++) { var a = p[i], b = p[(i + 1) % p.length]; q.push([a[0] * .75 + b[0] * .25, a[1] * .75 + b[1] * .25], [a[0] * .25 + b[0] * .75, a[1] * .25 + b[1] * .75]); }
      p = q;
    }
    return p;
  }
  var shapes = polys.map(function (p) {
    var pts = p.map(function (q) { return [(q[0] - LON0) * K, LAT0 - q[1]]; });
    pts = chaikin(pts, 1);
    var out = [], m = pts.length;
    for (var i = 0; i < m; i++) {
      var a = pts[(i - 1 + m) % m], b = pts[(i + 1) % m], c = pts[i];
      var nx = b[1] - a[1], ny = -(b[0] - a[0]), l = Math.sqrt(nx * nx + ny * ny) || 1;
      var j = (fbm(c[0] * 3.5, c[1] * 3.5, 4) - 0.5) * 0.12;
      out.push([c[0] + nx / l * j, c[1] + ny / l * j]);
    }
    return chaikin(out, 1);
  });
  var built = null;
  function smooth(t) { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); }
  function build(W, H) {
    var scale = Math.min(W / GW, H / GH), ox = (W - GW * scale) / 2, oy = (H - GH * scale) / 2;
    var mc = document.createElement('canvas'); mc.width = W; mc.height = H;
    var mx = mc.getContext('2d'); mx.fillStyle = '#000';
    mx.beginPath();
    shapes.forEach(function (s) { s.forEach(function (p, i) { var x = ox + p[0] * scale, y = oy + p[1] * scale; if (i) mx.lineTo(x, y); else mx.moveTo(x, y); }); mx.closePath(); });
    mx.fill();
    var mask = mx.getImageData(0, 0, W, H).data;
    var N = W * H, land = new Float32Array(N);
    for (var i = 0; i < N; i++) land[i] = mask[i * 4 + 3] / 255;
    // low-res blur for coast distance
    var f = 4, lw = Math.ceil(W / f), lh = Math.ceil(H / f), lo = new Float32Array(lw * lh);
    for (var y = 0; y < lh; y++) for (var x = 0; x < lw; x++) lo[y * lw + x] = land[Math.min(H - 1, y * f) * W + Math.min(W - 1, x * f)];
    function blur(src, r, it) {
      var a = src.slice(), b = new Float32Array(a.length);
      for (var k = 0; k < it; k++) {
        for (var y = 0; y < lh; y++) { var s = 0; for (var x = -r; x <= r; x++) s += a[y * lw + Math.max(0, Math.min(lw - 1, x))]; for (x = 0; x < lw; x++) { b[y * lw + x] = s / (2 * r + 1); s += a[y * lw + Math.min(lw - 1, x + r + 1)] - a[y * lw + Math.max(0, x - r)]; } }
        for (x = 0; x < lw; x++) { s = 0; for (y = -r; y <= r; y++) s += b[Math.max(0, Math.min(lh - 1, y)) * lw + x]; for (y = 0; y < lh; y++) { a[y * lw + x] = s / (2 * r + 1); s += b[Math.min(lh - 1, y + r + 1) * lw + x] - b[Math.max(0, y - r) * lw + x]; } }
      }
      return a;
    }
    var rr = Math.max(2, Math.round(lw / 40));
    var far = blur(lo, rr * 3, 3), near = blur(lo, Math.max(1, Math.round(rr * 0.7)), 2);
    function sample(arr, x, y) { var fx = Math.min(lw - 1.001, x / f), fy = Math.min(lh - 1.001, y / f), xi = Math.floor(fx), yi = Math.floor(fy), u = fx - xi, v = fy - yi; return arr[yi * lw + xi] * (1 - u) * (1 - v) + arr[yi * lw + xi + 1] * u * (1 - v) + arr[(yi + 1) * lw + xi] * (1 - u) * v + arr[(yi + 1) * lw + xi + 1] * u * v; }
    var hgt = new Float32Array(N), col = new Float32Array(N * 3);
    var C = { red: [168, 88, 54], rust: [190, 116, 70], sand: [204, 166, 114], lime: [196, 178, 138], olive: [140, 122, 78], sav: [112, 112, 66], green: [72, 98, 58], deep: [46, 76, 48], salt: [230, 224, 208] };
    function mix3(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      i = y * W + x; if (land[i] < 0.01) continue;
      var gx = (x - ox) / scale, gy = (y - oy) / scale, lon = gx / K + LON0, lat = LAT0 - gy;
      var interior = sample(far, x, y);
      var n1 = fbm(gx * 0.55, gy * 0.55, 5), n2 = fbm(gx * 1.6 + 7, gy * 1.6, 4);
      var ridge = 0;
      for (var r = 0; r < ranges.length; r++) { var R = ranges[r], d = 99; for (var s = 0; s < R.pts.length - 1; s++) d = Math.min(d, segDist(gx, gy, R.pts[s], R.pts[s + 1])); ridge += R.h * Math.exp(-(d * d) / (R.w * R.w)); }
      var rough = 1 - Math.abs(fbm(gx * 1.4, gy * 1.4, 5) * 2 - 1);
      hgt[i] = 0.22 * n1 + ridge * (0.25 + 0.95 * rough * rough) + 0.03 * fbm(gx * 5, gy * 5, 3);
      var east = smooth((lon - 141.5) / 5), trop = smooth((lat + 19.5) / 6), sw = smooth((-lat - 30) / 3) * smooth((119.5 - lon) / 3);
      var se = smooth((-lat - 34) / 2.5) * smooth((lon - 137) / 4), tas = smooth((-lat - 39.5) / 1);
      var bight = smooth((-lat - 29) / 2) * smooth((lon - 123.5) / 2) * smooth((136 - lon) / 2);
      var regionW = Math.max(east, 0.72 * trop, 0.95 * sw, 0.85 * se, tas) * (1 - 0.85 * bight);
      var coastal = 1 - smooth((interior - 0.42) / 0.5);
      var hum = regionW * (0.25 + 0.75 * coastal) + 0.25 * ridge * regionW + (n1 - 0.5) * 0.3;
      hum = Math.max(0, Math.min(1, hum));
      var dune = fbm((gx * 0.8 + gy * 0.6) * 1.0, (gy * 0.8 - gx * 0.6) * 6, 3);
      var desert = mix3(C.red, C.rust, 0.35 + 0.4 * smooth(dune * 1.3 - 0.15));
      desert = mix3(desert, C.sand, smooth((n2 - 0.42) * 2.5) * 0.55);
      desert = mix3(desert, C.lime, bight * 0.75);
      var c = mix3(desert, C.olive, smooth(hum / 0.4) * 0.7);
      c = mix3(c, C.sav, smooth((hum - 0.3) / 0.3) * 0.8);
      c = mix3(c, C.green, smooth((hum - 0.55) / 0.3));
      c = mix3(c, C.deep, smooth((hum - 0.82) / 0.18));
      for (var L = 0; L < lakes.length; L++) {
        var lk = lakes[L], ex = (lon - lk[0]) / lk[2], ey = (lat - lk[1]) / lk[3];
        var e = ex * ex + ey * ey + (fbm(gx * 5, gy * 5, 3) - 0.5) * 1.3;
        if (e < 1) { var t = smooth((1 - e) * 2); c = mix3(c, C.salt, t * 0.8); hgt[i] -= 0.03 * t; }
      }
      col[i * 3] = c[0]; col[i * 3 + 1] = c[1]; col[i * 3 + 2] = c[2];
    }
    var dayC = document.createElement('canvas'); dayC.width = W; dayC.height = H;
    var nightC = document.createElement('canvas'); nightC.width = W; nightC.height = H;
    var dd = dayC.getContext('2d').createImageData(W, H), nd = nightC.getContext('2d').createImageData(W, H);
    var zs = 26 / scale * 10;
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      i = y * W + x; var o = i * 4;
      var a = land[i];
      if (a < 0.01) {
        var shelf = sample(near, x, y);
        if (shelf > 0.02) { var sa = Math.min(1, shelf * 1.8); dd.data[o] = 78; dd.data[o + 1] = 186; dd.data[o + 2] = 196; dd.data[o + 3] = Math.round(sa * sa * 150); nd.data[o] = 12; nd.data[o + 1] = 34; nd.data[o + 2] = 58; nd.data[o + 3] = Math.round(sa * sa * 140); }
        continue;
      }
      var xl = x > 0 ? hgt[i - 1] : hgt[i], xr = x < W - 1 ? hgt[i + 1] : hgt[i], yu = y > 0 ? hgt[i - W] : hgt[i], ydn = y < H - 1 ? hgt[i + W] : hgt[i];
      var sx = (xr - xl) * zs, sy = (ydn - yu) * zs;
      var shade = Math.max(0.72, Math.min(1.22, 1 + (-sx * 0.7 - sy * 0.7) * 0.55));
      var R0 = col[i * 3] * shade, G0 = col[i * 3 + 1] * shade, B0 = col[i * 3 + 2] * shade;
      dd.data[o] = Math.min(255, R0); dd.data[o + 1] = Math.min(255, G0); dd.data[o + 2] = Math.min(255, B0); dd.data[o + 3] = Math.round(a * 255);
      var lum = (R0 * 0.3 + G0 * 0.59 + B0 * 0.11) / 255; lum = lum * lum;
      nd.data[o] = 6 + R0 * 0.13 + lum * 8; nd.data[o + 1] = 12 + G0 * 0.15 + lum * 14; nd.data[o + 2] = 30 + B0 * 0.2 + lum * 34; nd.data[o + 3] = Math.round(a * 255);
    }
    dayC.getContext('2d').putImageData(dd, 0, 0);
    var nx2 = nightC.getContext('2d'); nx2.putImageData(nd, 0, 0);
    nx2.globalCompositeOperation = 'lighter';
    towns.forEach(function (t) {
      var px = ox + (t[0] - LON0) * K * scale, py = oy + (LAT0 - t[1]) * scale, g = scale * (0.18 + t[2] * 0.2);
      var gr = nx2.createRadialGradient(px, py, 0, px, py, g);
      gr.addColorStop(0, 'rgba(255,236,190,.95)'); gr.addColorStop(0.18, 'rgba(255,196,110,.55)'); gr.addColorStop(1, 'rgba(255,150,60,0)');
      nx2.fillStyle = gr; nx2.beginPath(); nx2.arc(px, py, g, 0, 6.2832); nx2.fill();
      if (t[2] > 1) for (var k = 0; k < t[2] * 14; k++) { var ang = hash(k, t[0] * 100 | 0) * 6.28, rd = hash(k + 7, t[1] * 100 | 0) * g * 0.9; nx2.fillStyle = 'rgba(255,214,150,.55)'; nx2.fillRect(px + Math.cos(ang) * rd, py + Math.sin(ang) * rd, 1.2, 1.2); }
    });
    nx2.globalCompositeOperation = 'source-over';
    built = { W: W, H: H, scale: scale, ox: ox, oy: oy, dayC: dayC, nightC: nightC,
      mw: 120, mh: Math.round(120 * H / W) };
    built.maskC = document.createElement('canvas'); built.maskC.width = built.mw; built.maskC.height = built.mh;
    built.twC = document.createElement('canvas'); built.twC.width = built.mw; built.twC.height = built.mh;
    built.tmp = document.createElement('canvas'); built.tmp.width = W; built.tmp.height = H;
    return built;
  }
  function sun(ms) {
    var r = Math.PI / 180, d = ms / 86400000 + 2440587.5 - 2451545.0;
    var g = (357.529 + 0.98560028 * d) * r, q = 280.459 + 0.98564736 * d;
    var L = (q + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * r, e = (23.439 - 0.00000036 * d) * r;
    var ra = Math.atan2(Math.cos(e) * Math.sin(L), Math.cos(L)), dec = Math.asin(Math.sin(e) * Math.sin(L));
    var gmst = ((18.697374558 + 24.06570982441908 * d) % 24 + 24) % 24;
    var lon = (ra / r / 15 - gmst) * 15; lon = ((lon % 360) + 540) % 360 - 180;
    return { dec: dec, lon: lon };
  }
  return {
    draw: function (canvas, ms, dark) {
      var Wc = canvas.clientWidth, Hc = canvas.clientHeight; if (!Wc || !Hc) return;
      var dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.min(1400, Math.round(Wc * dpr)), H = Math.round(W * Hc / Wc);
      if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
      if (!built || built.W !== W || built.H !== H) build(W, H);
      var b = built, ctx = canvas.getContext('2d');
      var S = sun(ms), r = Math.PI / 180;
      var mctx = b.maskC.getContext('2d'), md = mctx.createImageData(b.mw, b.mh);
      var tctx = b.twC.getContext('2d'), td = tctx.createImageData(b.mw, b.mh);
      for (var y = 0; y < b.mh; y++) for (var x = 0; x < b.mw; x++) {
        var px = (x + 0.5) * b.W / b.mw, py = (y + 0.5) * b.H / b.mh;
        var lon = (px - b.ox) / b.scale / K + LON0, lat = LAT0 - (py - b.oy) / b.scale;
        var el = Math.asin(Math.sin(lat * r) * Math.sin(S.dec) + Math.cos(lat * r) * Math.cos(S.dec) * Math.cos((lon - S.lon) * r)) / r;
        var night = smooth((1 - el) / 10), o = (y * b.mw + x) * 4;
        md.data[o + 3] = Math.round(night * 255);
        var tw = Math.exp(-Math.pow((el + 1) / 4.5, 2));
        td.data[o] = 255; td.data[o + 1] = 112; td.data[o + 2] = 64; td.data[o + 3] = Math.round(Math.min(1, tw) * 200);
      }
      mctx.putImageData(md, 0, 0); tctx.putImageData(td, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.drawImage(b.dayC, 0, 0);
      var t = b.tmp.getContext('2d');
      t.globalCompositeOperation = 'source-over'; t.clearRect(0, 0, W, H); t.imageSmoothingEnabled = true; t.imageSmoothingQuality = 'high';
      t.drawImage(b.twC, 0, 0, W, H); t.globalCompositeOperation = 'destination-in'; t.drawImage(b.dayC, 0, 0);
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 0.55; ctx.drawImage(b.tmp, 0, 0); ctx.globalAlpha = 1;
      t.globalCompositeOperation = 'source-over'; t.clearRect(0, 0, W, H);
      t.drawImage(b.maskC, 0, 0, W, H); t.globalCompositeOperation = 'source-in'; t.drawImage(b.nightC, 0, 0);
      ctx.drawImage(b.tmp, 0, 0);
      // graticule + zone borders
      var s = b.scale, P = function (lo, la) { return [b.ox + (lo - LON0) * K * s, b.oy + (LAT0 - la) * s]; };
      ctx.save(); ctx.lineWidth = Math.max(1, W / 900);
      ctx.strokeStyle = dark ? 'rgba(244,243,239,.10)' : 'rgba(9,9,9,.10)';
      for (var la = -10; la >= -40; la -= 10) { var p1 = P(LON0, la), p2 = P(LON0 + GW / K, la); ctx.beginPath(); ctx.moveTo(0, p1[1]); ctx.lineTo(W, p2[1]); ctx.stroke(); }
      for (var lo = 115; lo <= 150; lo += 5) { var q1 = P(lo, LAT0); ctx.beginPath(); ctx.moveTo(q1[0], 0); ctx.lineTo(q1[0], H); ctx.stroke(); }
      ctx.setLineDash([W / 300, W / 200]); ctx.strokeStyle = dark ? 'rgba(244,243,239,.55)' : 'rgba(9,9,9,.45)';
      [[[129,-14.9],[129,-31.7]],[[129,-26],[141,-26]],[[138,-16.3],[138,-26]],[[141,-26],[141,-38.1]],[[141,-29],[153.6,-28.2]]].forEach(function (sg) { var a = P(sg[0][0], sg[0][1]), c = P(sg[1][0], sg[1][1]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(c[0], c[1]); ctx.stroke(); });
      ctx.setLineDash([]); ctx.fillStyle = dark ? 'rgba(244,243,239,.6)' : 'rgba(9,9,9,.55)';
      ctx.font = Math.round(W / 95) + 'px "Courier New", monospace';
      for (la = -10; la >= -40; la -= 10) { var lp = P(LON0, la); ctx.fillText(Math.abs(la) + '°S', 4, lp[1] - 4); }
      for (lo = 115; lo <= 150; lo += 10) { var lq = P(lo, LAT0); ctx.fillText(lo + '°E', lq[0] + 4, H - 6); }
      ctx.restore();
    }
  };
}

window.VMMap = VMMap;
