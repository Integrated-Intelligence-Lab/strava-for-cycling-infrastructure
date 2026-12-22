/**
 * @fileoverview Draws the map, the scrolling story and the street cards.
 *
 * Both canvases show the same area. The lower one holds the background and is
 * only redrawn when the view changes. The upper one holds streets, counters
 * and moving dots.
 */

const COLORS = {
  missing: '#D9743A',
  independent: '#3A5DAE',
  beside: '#0F9385',
  doubt: '#A3336B',
  ink: '#1B2A4A',
};
const DOT_BANDS = {
  missing: '#FAE6DA',
  independent: '#DFE7F6',
  beside: '#D6EEEA',
  doubt: '#F5DFEA',
};
const TYPE_NAMES = {
  missing: 'Missing links',
  independent: 'Independent busy streets',
  beside: 'Cycle path available',
  doubt: 'In doubt',
};
const TYPE_TEXTS = {
  missing: '<b>Missing link:</b> it joins two existing separated paths.',
  independent:
    '<b>Independent busy street:</b> it is not connected to separated paths ' +
    'at both ends.',
};
/** Types that need an explanation per street. */
const SPECIAL_TYPES = ['beside', 'doubt'];
const RIDES_PER_DOT = 25;
/** Street that the story follows: Quai de Mariemont. */
const STORY_STREET_ID = 8;
const TILE_SIZE_M = 2000;
const PHONE_WIDTH_PX = 820;
const MIN_VIEW_PX = 60;

/** Steps of the story, in the order of the page. */
const Step = {
  TITLE: 0,
  COUNTERS: 1,
  STRAVA: 2,
  ESTIMATE: 3,
  ALL_STREETS: 4,
  EXPLORE: 5,
};

const byElementId = (id) => document.getElementById(id);
const readJson = (id) => JSON.parse(byElementId(id).textContent);
const formatNumber = (value) => value.toLocaleString('en-GB');
const roundTo = (value, unit) => Math.round(value / unit) * unit;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const escapeHtml = (text) =>
  String(text).replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`);

const results = readJson('results');
const basemap = readJson('basemap');
const reducedMotion = matchMedia('(prefers-reduced-motion:reduce)');

/* ---------- geometry ---------- */

/** Turns [x0, y0, x1, y1, ...] into [[x0, y0], [x1, y1], ...]. */
function toPoints(flat) {
  const points = [];
  for (let i = 0; i < flat.length; i += 2) points.push([flat[i], flat[i + 1]]);
  return points;
}

/** Returns [minX, minY, maxX, maxY] of a list of points. */
function boundsOf(points) {
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

/** Returns the bounds around a list of bounds. */
function joinBounds(list) {
  return list.reduce((a, b) => [
    Math.min(a[0], b[0]),
    Math.min(a[1], b[1]),
    Math.max(a[2], b[2]),
    Math.max(a[3], b[3]),
  ]);
}

/** Adds points, distances along the line and bounds to a street. */
function measureStreet(street) {
  const points = toPoints(street.line);
  const distances = [0];
  for (let i = 1; i < points.length; i++) {
    const dx = points[i][0] - points[i - 1][0];
    const dy = points[i][1] - points[i - 1][1];
    distances.push(distances[i - 1] + Math.hypot(dx, dy));
  }
  return {
    ...street,
    points,
    distances,
    length: distances.at(-1),
    bounds: boundsOf(points),
  };
}

/** Returns [x, y, directionX, directionY] at a distance along a street. */
function positionAlong(street, distance) {
  const {points, distances} = street;
  let i = 1;
  while (i < distances.length - 1 && distances[i] < distance) i++;
  const [startX, startY] = points[i - 1];
  const [endX, endY] = points[i];
  const length = distances[i] - distances[i - 1] || 1;
  const share = (distance - distances[i - 1]) / length;
  return [
    startX + (endX - startX) * share,
    startY + (endY - startY) * share,
    (endX - startX) / length,
    (endY - startY) / length,
  ];
}

/** Builds one path from many flat lines. */
function toPath(lines, isClosed = false) {
  const path = new Path2D();
  for (const line of lines) {
    path.moveTo(line[0], line[1]);
    for (let i = 2; i < line.length; i += 2) path.lineTo(line[i], line[i + 1]);
    if (isClosed) path.closePath();
  }
  return path;
}

/** Groups lines in tiles, so that only what is on screen gets drawn. */
function toTiles(lines) {
  const tiles = new Map();
  for (const line of lines) {
    const column = Math.trunc(line[0] / TILE_SIZE_M);
    const row = Math.trunc(line[1] / TILE_SIZE_M);
    const key = `${column},${row}`;
    if (!tiles.has(key)) tiles.set(key, []);
    tiles.get(key).push(line);
  }
  return [...tiles.values()].map((tile) => ({
    bounds: joinBounds(tile.map((line) => boundsOf(toPoints(line)))),
    path: toPath(tile),
  }));
}

/* ---------- data ---------- */

const counters = results.counters;
const busiestCounter = counters[0];
const streets = results.streets.map(measureStreet);
const streetsById = new Map(streets.map((street) => [street.id, street]));
const storyStreet = streetsById.get(STORY_STREET_ID);
const highest = {
  strava: Math.max(...streets.map((street) => street.strava)),
  est: Math.max(...streets.map((street) => street.est)),
};
const ringBounds = (rings) =>
  joinBounds(rings.map((ring) => boundsOf(toPoints(ring))));
const regionBounds = ringBounds(results.region);
const municipalities = results.municipalities.map((municipality) => ({
  ...municipality,
  bounds: ringBounds(municipality.rings),
}));

const shapes = {
  region: toPath(results.region, true),
  municipalities: toPath(
    municipalities.flatMap((m) => m.rings),
    true,
  ),
  green: toPath(basemap.green.flat(), true),
  water: toPath(basemap.water.flat(), true),
  majorRoads: toTiles(basemap.major),
  tertiaryRoads: toTiles(basemap.tertiary),
  minorRoads: toTiles(basemap.minor),
  paths: toTiles(results.network),
};

/* ---------- state ---------- */

const state = {
  step: Step.TITLE,
  measure: 'est',
  types: {missing: true, independent: true, beside: true, doubt: true},
  municipality: '',
  selected: null,
  hovered: null,
  isPaused: false,
};
/** How far each layer has appeared, from 0 to 1. */
const progress = {paths: 0, counters: 0, streets: 0, strava: 0, others: 0};
/** How much a layer appears per second. */
const APPEAR_RATES = {
  paths: 1.1,
  counters: 1.3,
  streets: 0.9,
  strava: 2,
  others: 0.75,
};

const stage = byElementId('stage');
const baseCanvas = byElementId('base');
const liveCanvas = byElementId('live');
const base = baseCanvas.getContext('2d');
const live = liveCanvas.getContext('2d');
let width = 0;
let height = 0;
let pixelRatio = 1;
/** Centre of the view in metres and its scale in pixels per metre. */
let camera = {x: 0, y: 0, scale: 0.05};
let flight = null;
let isBaseOutdated = true;

const isPhone = () => width <= PHONE_WIDTH_PX;
const screenX = (x) => (x - camera.x) * camera.scale + width / 2;
const screenY = (y) => height / 2 - (y - camera.y) * camera.scale;
const isExploring = () => state.step === Step.EXPLORE;
const isOnStoryStreet = () =>
  state.step === Step.STRAVA || state.step === Step.ESTIMATE;
const isShown = (street) =>
  state.types[street.type] &&
  (!state.municipality || street.mun.includes(state.municipality));

/* ---------- camera ---------- */

/**
 * Finds the view that shows an area.
 * @param {!Array<number>} bounds Area in metres.
 * @param {!Array<number>} padding Free pixels: top, right, bottom, left.
 * @param {number=} maxScale Largest scale to use.
 * @return {{x: number, y: number, scale: number}}
 */
function fitView(bounds, padding, maxScale = 9) {
  const [top, right, bottom, left] = padding;
  const [minX, minY, maxX, maxY] = bounds;
  const scale = Math.min(
    // Small screens can have less room than the padding asks for.
    Math.max(width - left - right, MIN_VIEW_PX) / Math.max(maxX - minX, 1),
    Math.max(height - top - bottom, MIN_VIEW_PX) / Math.max(maxY - minY, 1),
    maxScale,
  );
  return {
    x: (minX + maxX) / 2 - (left - right) / 2 / scale,
    y: (minY + maxY) / 2 + (top - bottom) / 2 / scale,
    scale,
  };
}

/** Returns the view that belongs to the current step and selection. */
function currentView() {
  const phone = isPhone();
  const textWidth = Math.min(width * 0.42, 620);
  if (isOnStoryStreet()) {
    const padding = phone
      ? [150, 34, height * 0.5, 34]
      : [170, 80, 120, textWidth + 30];
    return fitView(storyStreet.bounds, padding, 2.2);
  }
  if (state.step === Step.TITLE) {
    const padding = phone
      ? [height * 0.46, 20, 16, 20]
      : [40, 48, 40, Math.min(width * 0.46, 672)];
    return fitView(regionBounds, padding);
  }
  if (!isExploring()) {
    const padding = phone
      ? [84, 20, height * 0.46, 20]
      : [40, 48, 40, textWidth];
    return fitView(regionBounds, padding);
  }
  if (state.selected) {
    const padding = phone ? [250, 40, 380, 40] : [90, 430, 110, 410];
    return fitView(state.selected.bounds, padding, 2.2);
  }
  const municipality = municipalities.find((m) => m.fr === state.municipality);
  const padding = phone ? [200, 14, 70, 14] : [36, 60, 36, 390];
  return fitView(municipality ? municipality.bounds : regionBounds, padding);
}

/** Moves the camera to a view, slower when it is further away. */
function flyTo(target = currentView()) {
  if (reducedMotion.matches || !width) {
    camera = target;
    flight = null;
    isBaseOutdated = true;
  } else {
    const dx = screenX(target.x) - width / 2;
    const dy = screenY(target.y) - height / 2;
    const distance = Math.hypot(dx, dy) / Math.max(width, height);
    const zoomChange = Math.abs(Math.log(target.scale / camera.scale));
    flight = {
      from: {...camera},
      to: target,
      startMs: performance.now(),
      durationMs: Math.min(1900, 350 + distance * 350 + zoomChange * 420),
    };
  }
  requestFrame();
}

/** Moves the camera along its flight. */
function moveCamera(nowMs) {
  if (!flight) return;
  const {from, to, startMs, durationMs} = flight;
  const time = clamp((nowMs - startMs) / durationMs, 0, 1);
  const eased = time < 0.5 ? 4 * time ** 3 : 1 - (-2 * time + 2) ** 3 / 2;
  const scale = from.scale * (to.scale / from.scale) ** eased;
  // Keeps the target steady on screen while the scale changes.
  const scaleChange = to.scale - from.scale;
  const share =
    Math.abs(scaleChange) < 1e-9
      ? eased
      : (((scale - from.scale) / scaleChange) * to.scale) / scale;
  camera = {
    scale,
    x: from.x + (to.x - from.x) * share,
    y: from.y + (to.y - from.y) * share,
  };
  isBaseOutdated = true;
  if (time === 1) {
    camera = to;
    flight = null;
  }
}

/** Returns the view after zooming around a point on the screen. */
function zoomedView(factor, x = width / 2, y = height / 2) {
  const scale = clamp(camera.scale * factor, 0.02, 4);
  const mapX = camera.x + (x - width / 2) / camera.scale;
  const mapY = camera.y - (y - height / 2) / camera.scale;
  return {
    scale,
    x: mapX - (x - width / 2) / scale,
    y: mapY + (y - height / 2) / scale,
  };
}

/* ---------- background ---------- */

/** Draws the lines of all tiles on screen. The width is in pixels. */
function strokeTiles(tiles, color, lineWidth) {
  const pixel = 1 / camera.scale;
  const halfWidth = (width / 2) * pixel + 60;
  const halfHeight = (height / 2) * pixel + 60;
  base.strokeStyle = color;
  base.lineWidth = lineWidth * pixel;
  for (const {bounds, path} of tiles) {
    const isOnScreen =
      bounds[0] < camera.x + halfWidth &&
      bounds[2] > camera.x - halfWidth &&
      bounds[1] < camera.y + halfHeight &&
      bounds[3] > camera.y - halfHeight;
    if (isOnScreen) base.stroke(path);
  }
}

/** Draws the roads. Small streets fade in when zooming. */
function drawRoads() {
  const zoom = camera.scale;
  if (zoom > 0.12) {
    base.globalAlpha = Math.min(1, (zoom - 0.12) / 0.15);
    strokeTiles(shapes.minorRoads, '#E6EBF4', Math.max(1, 8 * zoom));
    base.globalAlpha = 1;
  }
  strokeTiles(shapes.tertiaryRoads, '#E3E9F3', Math.max(0.8, 10 * zoom));
  strokeTiles(shapes.majorRoads, '#D8E0EE', Math.max(1.2, 14 * zoom));
}

/** Draws the separated paths, growing from the centre of the region. */
function drawPaths() {
  if (progress.paths === 0) return;
  const [minX, minY, maxX, maxY] = regionBounds;
  const radius = progress.paths * 11500;
  base.beginPath();
  base.arc((minX + maxX) / 2, (minY + maxY) / 2, radius, 0, 7);
  base.clip();
  const minWidth = camera.scale < 0.12 ? 1.7 : 2.4;
  strokeTiles(shapes.paths, '#98A3B5', Math.max(minWidth, 4 * camera.scale));
}

/** Draws everything that does not move by itself. */
function drawBase() {
  isBaseOutdated = false;
  const pixel = 1 / camera.scale;
  const scale = camera.scale * pixelRatio;
  base.setTransform(1, 0, 0, 1, 0, 0);
  base.fillStyle = '#DDE6F3';
  base.fillRect(0, 0, baseCanvas.width, baseCanvas.height);
  base.setTransform(
    scale,
    0,
    0,
    -scale,
    (width / 2) * pixelRatio - camera.x * scale,
    (height / 2) * pixelRatio + camera.y * scale,
  );
  base.lineJoin = 'round';
  base.lineCap = 'round';

  base.save();
  base.shadowColor = '#1b2a4a33';
  base.shadowBlur = 26 * pixelRatio;
  base.fillStyle = '#fff';
  base.fill(shapes.region);
  base.restore();

  base.save();
  base.clip(shapes.region);
  base.fillStyle = '#E9F1E6';
  base.fill(shapes.green, 'evenodd');
  base.fillStyle = '#C6D8EF';
  base.fill(shapes.water, 'evenodd');
  drawRoads();
  base.strokeStyle = '#BCC8DD';
  base.lineWidth = 1.1 * pixel;
  base.setLineDash([5 * pixel, 4 * pixel]);
  base.stroke(shapes.municipalities);
  base.setLineDash([]);
  drawPaths();
  base.restore();

  base.strokeStyle = '#8794AB';
  base.lineWidth = 1.6 * pixel;
  base.stroke(shapes.region);
}

/* ---------- streets, counters and dots ---------- */

/** Adds the first part of a street to the current path. */
function traceStreet(street, share = 1) {
  const {points, distances} = street;
  const end = street.length * share;
  live.beginPath();
  live.moveTo(screenX(points[0][0]), screenY(points[0][1]));
  for (let i = 1; i < points.length; i++) {
    const isLast = distances[i] > end;
    const [x, y] = isLast ? positionAlong(street, end) : points[i];
    live.lineTo(screenX(x), screenY(y));
    if (isLast) break;
  }
}

/** Draws a street as a line of one colour. */
function strokeStreet(street, color, lineWidth, share = 1) {
  traceStreet(street, share);
  live.strokeStyle = color;
  live.lineWidth = lineWidth;
  live.stroke();
}

/** Draws a filled circle. */
function fillCircle(x, y, radius, color) {
  live.beginPath();
  live.arc(x, y, radius, 0, 7);
  live.fillStyle = color;
  live.fill();
}

/** Returns a random number generator that always gives the same series. */
function seededRandom(seed) {
  let value = seed;
  return () => {
    value = (value * 16807) % 2147483647;
    return value / 2147483647;
  };
}

const dotsPerStreet = new Map();

/** Returns the dots of a street, always in the same places. */
function dotsOf(street) {
  if (!dotsPerStreet.has(street.id)) {
    const random = seededRandom(street.id * 7919 + 13);
    const count = Math.round(street.est / RIDES_PER_DOT);
    const dots = Array.from({length: count}, (_, i) => ({
      start: (i * 0.618034 + random() * 0.02) % 1,
      speed: 34 + random() * 26,
      direction: random() < 0.5 ? -1 : 1,
      offset: 0.16 + random() * 0.84,
      appearsAt: random(),
    }));
    dotsPerStreet.set(street.id, dots);
  }
  return dotsPerStreet.get(street.id);
}

/** Seconds that the dots have been moving. */
let dotClock = 0;

/** Draws one dot, fading out towards both ends of the street. */
function drawDot(street, dot, {color, radius, opacity, halfBand}) {
  const lengthPx = street.length * camera.scale;
  const travelled = (dot.direction * dot.speed * dotClock) / lengthPx;
  let share = (dot.start + travelled) % 1;
  if (share < 0) share++;
  const fade = Math.min(1, (Math.min(share, 1 - share) * lengthPx) / 14);
  if (opacity * fade <= 0) return;
  const [x, y, dx, dy] = positionAlong(street, share * street.length);
  const side = dot.direction * dot.offset * halfBand;
  live.globalAlpha = opacity * fade;
  fillCircle(screenX(x) + dy * side, screenY(y) + dx * side, radius, color);
}

/** Draws a street as a band with one dot per 25 rides. */
function drawDots(street) {
  const phone = isPhone();
  const halfBand = phone ? 17 : 25;
  const dots = dotsOf(street);
  const stravaCount = Math.max(1, Math.round(street.strava / RIDES_PER_DOT));
  strokeStreet(street, '#fff', 2 * halfBand + 14);
  strokeStreet(street, DOT_BANDS[street.type], 2 * halfBand + 8);
  for (const dot of dots.slice(stravaCount)) {
    const appeared = progress.others * 1.6 - dot.appearsAt * 0.6;
    drawDot(street, dot, {
      color: COLORS[street.type],
      radius: phone ? 2.7 : 3.4,
      opacity: clamp(appeared, 0, 1),
      halfBand,
    });
  }
  for (const dot of dots.slice(0, stravaCount)) {
    drawDot(street, dot, {
      color: COLORS.ink,
      radius: phone ? 4 : 5.2,
      opacity: progress.strava,
      halfBand,
    });
  }
  live.globalAlpha = 1;
}

/** Returns the line width of a street, wider when more people ride there. */
function widthOf(street) {
  const share = street[state.measure] / highest[state.measure];
  return 2.6 + (isPhone() ? 7 : 10) * share;
}

/** Draws all streets except the one that is shown with dots. */
function drawStreets(focus) {
  // The busiest street comes last, on top of the others.
  for (let i = streets.length - 1; i >= 0; i--) {
    const street = streets[i];
    const delay = i / streets.length;
    const share = clamp(progress.streets * 2 - delay, 0, 1);
    if (street === focus || share === 0) continue;
    const isActive = !isExploring() || isShown(street);
    const lineWidth = isExploring() ? widthOf(street) : 4.5;
    const border = street === state.hovered ? 7 : 3;
    live.globalAlpha = isActive ? (focus ? 0.55 : 1) : 0.12;
    strokeStreet(street, '#fff', lineWidth + border, share);
    strokeStreet(street, COLORS[street.type], lineWidth, share);
  }
  live.globalAlpha = 1;
}

/** Draws the counters, larger when more people pass. */
function drawCounters() {
  const isSmall = !isExploring() && state.step > Step.COUNTERS;
  counters.forEach((counter, i) => {
    const delay = i / counters.length;
    const share = clamp(progress.counters * 2 - delay, 0, 1);
    if (share === 0) return;
    const volume = Math.sqrt(counter.day / busiestCounter.day);
    const size = (4 + (isPhone() ? 6 : 9) * volume) * share;
    const radius = isSmall || isExploring() ? size * 0.72 : size;
    const [x, y] = [screenX(counter.xy[0]), screenY(counter.xy[1])];
    const isHovered = counter === state.hovered;
    fillCircle(x, y, radius + 2, '#fff');
    fillCircle(x, y, radius, isHovered ? COLORS.missing : COLORS.ink);
    fillCircle(x, y, radius * 0.38, '#fff');
  });
}

/** Draws everything that moves. */
function drawLive() {
  live.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  live.clearRect(0, 0, width, height);
  live.lineCap = 'round';
  live.lineJoin = 'round';
  let focus = null;
  if (isExploring()) focus = state.selected;
  else if (isOnStoryStreet()) focus = storyStreet;
  drawStreets(focus);
  if (focus) drawDots(focus);
  drawCounters();
}

/* ---------- labels on the map ---------- */

/** Adds a label to the map. */
function addLabel(className, lines) {
  const label = document.createElement('div');
  label.className = `tag ${className}`;
  label.innerHTML = lines.map(escapeHtml).join('<br>');
  byElementId('tags').append(label);
  return label;
}

const streetLabel = addLabel('plate', [storyStreet.fr, storyStreet.nl]);
const counterLabel = addLabel('dot', [
  `${busiestCounter.fr}: ${formatNumber(busiestCounter.day)} a weekday`,
]);

/** Moves the labels along with the map. */
function placeLabels() {
  const xs = storyStreet.points.map((point) => screenX(point[0]));
  const ys = storyStreet.points.map((point) => screenY(point[1]));
  const middle = xs.reduce((sum, x) => sum + x, 0) / xs.length;
  const top = Math.min(...ys) - (isPhone() ? 26 : 44);
  streetLabel.style.left = `${clamp(middle, 120, width - 120)}px`;
  streetLabel.style.top = `${top}px`;
  streetLabel.classList.toggle('on', isOnStoryStreet() && !flight);

  counterLabel.style.left = `${screenX(busiestCounter.xy[0])}px`;
  counterLabel.style.top = `${screenY(busiestCounter.xy[1]) - 20}px`;
  const isReady = progress.counters > 0.9 && !flight;
  counterLabel.classList.toggle('on', state.step === Step.COUNTERS && isReady);
}

/* ---------- drawing loop: only runs while something moves ---------- */

let lastFrameMs = 0;
let frameRequest = 0;
let isStageVisible = true;

/** Asks for the next frame, unless that has been done already. */
function requestFrame() {
  if (!frameRequest) frameRequest = requestAnimationFrame(drawFrame);
}

/** Returns which layers should be visible now. */
function targetProgress() {
  const hasDots = isOnStoryStreet() || state.selected;
  const showsEstimate =
    state.step === Step.ESTIMATE ||
    (isExploring() && state.selected && state.measure === 'est');
  return {
    paths: 1,
    counters: state.step >= Step.COUNTERS ? 1 : 0,
    streets: state.step >= Step.ALL_STREETS ? 1 : 0,
    strava: hasDots ? 1 : 0,
    others: showsEstimate ? 1 : 0,
  };
}

/** Lets layers appear and disappear. Returns whether any still changes. */
function updateProgress(seconds) {
  const target = targetProgress();
  let isChanging = false;
  for (const layer of Object.keys(progress)) {
    const value = progress[layer];
    if (value === target[layer]) continue;
    const isLeaving = target[layer] < value;
    const change = reducedMotion.matches
      ? 1
      : APPEAR_RATES[layer] * (isLeaving ? 3 : 1) * seconds;
    progress[layer] = isLeaving
      ? Math.max(target[layer], value - change)
      : Math.min(target[layer], value + change);
    if (layer === 'paths') isBaseOutdated = true;
    isChanging = true;
  }
  return isChanging;
}

/** Draws one frame. */
function drawFrame(nowMs) {
  frameRequest = 0;
  // A frame can carry a time just before the last one, hence the zero.
  const seconds = clamp((nowMs - lastFrameMs) / 1000, 0, 0.05);
  lastFrameMs = nowMs;
  moveCamera(nowMs);
  const isChanging = updateProgress(seconds);
  const hasDots = Boolean(isOnStoryStreet() || state.selected);
  const isMoving = hasDots && !state.isPaused && !reducedMotion.matches;
  if (isMoving) dotClock += seconds;
  stage.classList.toggle('dots', hasDots);
  if (isBaseOutdated) drawBase();
  drawLive();
  placeLabels();
  if ((flight || isChanging || isMoving) && isStageVisible) requestFrame();
}

/* ---------- street card and menus ---------- */

/** Compares a street with the counters, as far as all models agree. */
function compareWithCounters(street) {
  const quieterCount = counters.filter(({day}) => day < street.low).length;
  if (quieterCount === 0) {
    return 'It is about as busy as the quietest counters, or quieter.';
  }
  const total = counters.length;
  const which =
    quieterCount === total ? `all ${total}` : `${quieterCount} of the ${total}`;
  return `All six models give more cyclists than ${which} counters.`;
}

/** Describes where a street lies and how long it is. */
function describeLocation(street) {
  const section = street.section
    ? `${street.section[0].toUpperCase()}${street.section.slice(1)}. `
    : '';
  const length =
    street.m < 1000 ? `${street.m} m` : `${(street.m / 1000).toFixed(1)} km`;
  return `${section}${street.mun.join(' and ')}, ${length}.`;
}

/** Writes the lowest and highest estimate, in tens. */
function formatRange(low, high) {
  const [from, to] = [low, high].map((value) =>
    formatNumber(roundTo(value, 10)),
  );
  return from === to ? `all about ${from}` : `${from} to ${to}`;
}

/** Returns the button to the street-level photos, if there are any. */
function viewsButtonHtml(street) {
  const hasViews = results.views.some((view) => view.place === street.id);
  return hasViews
    ? `<button data-place="${street.id}">Street-level photos</button>`
    : '';
}

/** Returns the aerial photo and the sources of a street. */
const photoOf = (street) =>
  results.photos.find((photo) => photo.street === street.id);

/** Builds the card of a street. */
function cardHtml(street) {
  const activeClass = (measure) => (state.measure === measure ? 'on' : '');
  const type = SPECIAL_TYPES.includes(street.type)
    ? `<b>${TYPE_NAMES[street.type]}:</b> ${escapeHtml(photoOf(street).caption)}`
    : TYPE_TEXTS[street.type];
  return `
    <div class="plate"><h3>
      <span>${escapeHtml(street.fr)}</span>
      <span>${escapeHtml(street.nl)}</span>
    </h3></div>
    <p class="where">${escapeHtml(describeLocation(street))}</p>
    <dl>
      <div class="${activeClass('strava')}">
        <dt>Strava trips</dt><dd>${formatNumber(street.strava)}</dd>
      </div>
      <div class="${activeClass('est')}">
        <dt>Estimated cyclists</dt>
        <dd>${formatNumber(roundTo(street.est, 10))}</dd>
      </div>
    </dl>
    <p class="range">
      Six trained models: ${formatRange(street.low, street.high)}
    </p>
    <p class="say">${type} ${compareWithCounters(street)}</p>
    ${viewsButtonHtml(street)}
    <nav>
      <button id="close">Back to map</button>
      <button id="prev" aria-label="Busier street">↑ Busier</button>
      <button id="next" aria-label="Quieter street">↓ Quieter</button>
    </nav>`;
}

/** Shows the card of the selected street. */
function updateCard() {
  const street = state.selected;
  if (!street) return;
  byElementId('card').innerHTML = cardHtml(street);
  byElementId('close').addEventListener('click', () => {
    selectStreet(null);
    byElementId('street').focus({preventScroll: true});
  });
  const ranked = streets
    .filter(isShown)
    .sort((a, b) => b[state.measure] - a[state.measure]);
  const rank = ranked.indexOf(street);
  for (const [id, target] of [
    ['prev', ranked[rank - 1]],
    ['next', ranked[rank + 1]],
  ]) {
    const button = byElementId(id);
    button.disabled = !target;
    button.addEventListener('click', () => {
      selectStreet(target);
      // The card was built again, so the focus has to be set again as well.
      const isEnabled = !byElementId(id).disabled;
      byElementId(isEnabled ? id : 'close').focus({preventScroll: true});
    });
  }
}

/** Selects a street, or none, and moves the map there. */
function selectStreet(street) {
  state.selected = street;
  state.hovered = null;
  showTip(null);
  stage.classList.toggle('picked', Boolean(street));
  updateCard();
  byElementId('street').value = street ? street.id : '';
  progress.strava = 0;
  progress.others = 0;
  flyTo();
}

/** Lists the streets that match the filters. */
function updateStreetMenu() {
  const shown = streets
    .filter(isShown)
    .sort((a, b) => a.fr.localeCompare(b.fr));
  const hint = shown.length
    ? `Choose from ${shown.length}`
    : `None of the ${streets.length} here`;
  const options = shown.map((street) => {
    const name = [street.fr, street.section].filter(Boolean).join(', ');
    return `<option value="${street.id}">${escapeHtml(name)}</option>`;
  });
  const menu = byElementId('street');
  menu.innerHTML = `<option value="">${hint}</option>${options.join('')}`;
  menu.value = state.selected ? state.selected.id : '';
}

/** Lists the municipalities with their number of streets. */
function fillMunicipalityMenu() {
  const options = [...municipalities]
    .sort((a, b) => a.fr.localeCompare(b.fr))
    .map(({fr, nl}) => {
      const count = streets.filter((street) => street.mun.includes(fr)).length;
      const name = fr === nl ? fr : `${fr} / ${nl}`;
      return (
        `<option value="${escapeHtml(fr)}">` +
        `${escapeHtml(name)} (${count})</option>`
      );
    });
  byElementId('mun').innerHTML =
    `<option value="">All of Brussels</option>${options.join('')}`;
}

/** Adds a checkbox for each type of street. */
function fillTypeFilter() {
  byElementId('types').innerHTML = Object.entries(TYPE_NAMES)
    .map(([type, name]) => {
      const count = streets.filter((street) => street.type === type).length;
      return `
        <label style="--c:${COLORS[type]}">
          <input type="checkbox" id="t-${type}" value="${type}" checked>
          <i></i>${name}<span>${count}</span>
        </label>`;
    })
    .join('');
}

/** Explains what the width of the lines means. */
function updateUnit() {
  const what = state.measure === 'est' ? 'cyclists' : 'Strava trips';
  byElementId('unit').textContent =
    `Average weekday, January to September 2024. Wider line: more ${what}.`;
}

/** Switches between Strava trips and estimated cyclists. */
function setMeasure(measure) {
  state.measure = measure;
  for (const button of document.querySelectorAll('[data-measure]')) {
    button.setAttribute('aria-pressed', button.dataset.measure === measure);
  }
  updateUnit();
  updateCard();
  requestFrame();
}

/** Connects the buttons and menus. */
function connectControls() {
  for (const button of document.querySelectorAll('[data-measure]')) {
    button.addEventListener('click', () => setMeasure(button.dataset.measure));
  }
  byElementId('types').addEventListener('change', (event) => {
    state.types[event.target.value] = event.target.checked;
    if (state.selected && !isShown(state.selected)) selectStreet(null);
    updateStreetMenu();
    updateCard();
    requestFrame();
  });
  byElementId('mun').addEventListener('change', (event) => {
    state.municipality = event.target.value;
    if (state.selected) selectStreet(null);
    updateStreetMenu();
    flyTo();
  });
  byElementId('street').addEventListener('change', (event) => {
    selectStreet(streetsById.get(Number(event.target.value)) || null);
  });
  byElementId('pause').addEventListener('click', () => {
    state.isPaused = !state.isPaused;
    byElementId('pause').textContent = state.isPaused
      ? 'Move dots'
      : 'Pause dots';
    lastFrameMs = performance.now();
    requestFrame();
  });
  byElementId('in').addEventListener('click', () => flyTo(zoomedView(1.8)));
  byElementId('out').addEventListener('click', () =>
    flyTo(zoomedView(1 / 1.8)),
  );
  byElementId('home').addEventListener('click', () => {
    state.municipality = '';
    byElementId('mun').value = '';
    updateStreetMenu();
    selectStreet(null);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && state.selected) selectStreet(null);
  });
}

/* ---------- pointing at the map ---------- */

/** Returns the distance on screen from a point to a street. */
function distanceToStreet(street, x, y) {
  let nearest = Infinity;
  for (let i = 1; i < street.points.length; i++) {
    const startX = screenX(street.points[i - 1][0]);
    const startY = screenY(street.points[i - 1][1]);
    const dx = screenX(street.points[i][0]) - startX;
    const dy = screenY(street.points[i][1]) - startY;
    const along = ((x - startX) * dx + (y - startY) * dy) / (dx ** 2 + dy ** 2);
    const share = clamp(along || 0, 0, 1);
    const distance = Math.hypot(
      startX + share * dx - x,
      startY + share * dy - y,
    );
    nearest = Math.min(nearest, distance);
  }
  return nearest;
}

/** Finds the closest item within reach. */
function findNearest(items, distanceTo, reachPx) {
  let nearest = null;
  let reach = reachPx;
  for (const item of items) {
    const distance = distanceTo(item);
    if (distance < reach) {
      reach = distance;
      nearest = item;
    }
  }
  return nearest;
}

/** Finds the counter or street under the pointer. Counters come first. */
function findAt(x, y) {
  const counter = findNearest(
    counters,
    ({xy}) => Math.hypot(screenX(xy[0]) - x, screenY(xy[1]) - y),
    15,
  );
  if (counter) return counter;
  const candidates = streets.filter(
    (street) => isShown(street) && street !== state.selected,
  );
  return findNearest(
    candidates,
    (street) => distanceToStreet(street, x, y),
    16,
  );
}

const isCounter = (item) => Boolean(item && item.xy);

/** Shows a short description next to the pointer. */
function showTip(item, x = 0, y = 0) {
  const tip = byElementId('tip');
  if (!item) {
    tip.style.display = 'none';
    return;
  }
  let title = item.fr;
  let volume = `${formatNumber(item.strava)} Strava trips`;
  if (isCounter(item)) {
    title = `Counter: ${item.fr}`;
    volume = `${formatNumber(item.day)} counted`;
  } else if (state.measure === 'est') {
    volume = `${formatNumber(roundTo(item.est, 10))} estimated cyclists`;
  }
  tip.innerHTML = `<b>${escapeHtml(title)}</b>${volume} per weekday`;
  tip.style.display = 'block';
  const margin = tip.offsetWidth / 2 + 8;
  tip.style.left = `${Math.max(margin, Math.min(width - margin, x))}px`;
  tip.style.top = `${Math.max(76, y)}px`;
}

const pointers = new Map();
let drag = null;

/** Pinches with two fingers. */
function pinch(event, previous) {
  const {pointerId, offsetX: x, offsetY: y} = event;
  const [, other] = [...pointers].find(([id]) => id !== pointerId);
  const before = Math.hypot(previous[0] - other[0], previous[1] - other[1]);
  const factor = Math.hypot(x - other[0], y - other[1]) / (before || 1);
  camera = zoomedView(factor, (x + other[0]) / 2, (y + other[1]) / 2);
  camera.x -= (x - previous[0]) / 2 / camera.scale;
  camera.y += (y - previous[1]) / 2 / camera.scale;
}

/** Moves or zooms the map while the pointer is down. */
function dragMap(event, previous) {
  const {offsetX: x, offsetY: y} = event;
  if (Math.hypot(x - drag.x, y - drag.y) > 4) drag.hasMoved = true;
  flight = null;
  if (pointers.size === 2) {
    pinch(event, previous);
  } else {
    camera.x -= (x - previous[0]) / camera.scale;
    camera.y += (y - previous[1]) / camera.scale;
  }
  pointers.set(event.pointerId, [x, y]);
  isBaseOutdated = true;
  state.hovered = null;
  showTip(null);
  liveCanvas.style.cursor = 'grabbing';
  requestFrame();
}

/** Selects what is under the pointer, unless the map was dragged. */
function releasePointer(event) {
  const wasDown = pointers.delete(event.pointerId);
  const isClick = event.type === 'pointerup' && wasDown && !drag.hasMoved;
  if (!isClick || !isExploring()) return;
  const item = findAt(event.offsetX, event.offsetY);
  if (item && !isCounter(item)) {
    selectStreet(item);
  } else {
    state.hovered = item;
    showTip(item, event.offsetX, event.offsetY);
  }
}

/** Connects mouse and touch. */
function connectPointer() {
  liveCanvas.addEventListener('pointerdown', (event) => {
    if (!isExploring()) return;
    pointers.set(event.pointerId, [event.offsetX, event.offsetY]);
    drag = {x: event.offsetX, y: event.offsetY, hasMoved: false};
    if (event.pointerType === 'mouse') {
      liveCanvas.setPointerCapture(event.pointerId);
    }
  });
  liveCanvas.addEventListener('pointermove', (event) => {
    if (!isExploring()) return;
    const previous = pointers.get(event.pointerId);
    // One finger scrolls the page, so it does not move the map.
    const isMouse = event.pointerType === 'mouse';
    if (previous && (isMouse || pointers.size === 2)) {
      dragMap(event, previous);
      return;
    }
    const item = findAt(event.offsetX, event.offsetY);
    if (item !== state.hovered) {
      state.hovered = item;
      requestFrame();
    }
    showTip(item, event.offsetX, event.offsetY);
    liveCanvas.style.cursor = item ? 'pointer' : 'grab';
  });
  liveCanvas.addEventListener('pointerup', releasePointer);
  liveCanvas.addEventListener('pointercancel', releasePointer);
  liveCanvas.addEventListener('pointerleave', () => {
    if (pointers.size) return;
    state.hovered = null;
    showTip(null);
    requestFrame();
  });
  const zoomWithWheel = (event) => {
    const hasModifier = event.ctrlKey || event.metaKey;
    if (!isExploring() || !hasModifier || event.target !== liveCanvas) return;
    event.preventDefault();
    flight = null;
    const factor = Math.exp(-event.deltaY * 0.004);
    camera = zoomedView(factor, event.offsetX, event.offsetY);
    isBaseOutdated = true;
    requestFrame();
  };
  stage.addEventListener('wheel', zoomWithWheel, {passive: false});
}

/* ---------- scrolling and size ---------- */

const stepElements = [...byElementId('steps').children];

/** Returns the step that is on screen. */
function visibleStep() {
  const line = window.innerHeight * (isPhone() ? 0.75 : 0.55);
  const topOf = (step) => stepElements[step].getBoundingClientRect().top;
  let step = stepElements.length - 1;
  while (step > 0 && topOf(step) > line) step--;
  // The controls wait until the last text has left the screen.
  const isEarly = topOf(Step.EXPLORE) > window.innerHeight * 0.25;
  return step === Step.EXPLORE && isEarly ? Step.ALL_STREETS : step;
}

/** Changes the map when another step comes on screen. */
function updateStep() {
  if (byElementId('view-map').hidden) return;
  const step = visibleStep();
  if (step === state.step) return;
  if (isExploring() && state.selected) {
    state.selected = null;
    stage.classList.remove('picked');
  }
  state.step = step;
  state.hovered = null;
  showTip(null);
  stage.classList.toggle('free', isExploring());
  updateStreetMenu();
  flyTo();
}

/** Fits the canvases to the window. */
function resize() {
  if (!stage.clientWidth) return; // The other tab is open.
  width = stage.clientWidth;
  height = stage.clientHeight;
  pixelRatio = Math.min(2, window.devicePixelRatio || 1);
  for (const canvas of [baseCanvas, liveCanvas]) {
    canvas.width = width * pixelRatio;
    canvas.height = height * pixelRatio;
  }
  camera = currentView();
  flight = null;
  isBaseOutdated = true;
  requestFrame();
}

/* ---------- aerial photos ---------- */

const PHOTO_SIZE_PX = [1050, 700];
const SCALE_BAR_M = 20;
const PHOTO_GROUPS = [
  {
    key: 'clear',
    title: 'Clear: no separated path',
    text:
      'These are the missing links and the independent busy streets on the ' +
      'map. Cyclists share the road here. A painted lane, a bus lane or a ' +
      'cycle street does not change that.',
    has: (street) => !SPECIAL_TYPES.includes(street.type),
  },
  {
    key: 'beside',
    title: 'Cycle path available, but many ride on the road next to it',
    text:
      'These streets are green on the map. A separated path runs within 10 ' +
      'metres, but Strava still records many riders on the road. Dotted ' +
      'lines are the other places where Strava records riders.',
    has: (street) => street.type === 'beside',
  },
  {
    key: 'doubt',
    title: 'In doubt',
    text:
      'These streets are purple on the map. All or part of them may already ' +
      'be separated from motor traffic.',
    has: (street) => street.type === 'doubt',
  },
];
const SOURCE_ANSWERS = {yes: 'Yes', partly: 'Partly', no: 'No'};
const PHOTO_SOURCES = [
  {key: 'mobility', name: 'Brussels Mobility', role: 'decides'},
  {key: 'photo', name: 'Aerial photo', role: 'check'},
  {key: 'street', name: 'Street photos', role: 'check'},
  {key: 'osm', name: 'OpenStreetMap', role: 'check'},
];

/** Returns the lines of a photo, each with a dark edge around it. */
function photoLinesHtml(lines, className) {
  const points = lines.map((line) => line.map(String).join(' '));
  const draw = (classes) =>
    points
      .map((list) => `<polyline class="${classes}" points="${list}"/>`)
      .join('');
  return draw(`${className} edge`) + draw(className);
}

/** Returns what each source says about a street, if that is known. */
function sourcesHtml(sources) {
  if (!sources.mobility) return '';
  const known = PHOTO_SOURCES.filter(({key}) => sources[key]);
  const rows = known.map(({key, name, role}) => {
    const {separated, text} = sources[key];
    return `<div class="${role}">
      <dt>${name}<span>${role}</span></dt>
      <dd>
        <b class="answer ${separated}">${SOURCE_ANSWERS[separated]}</b>
        ${escapeHtml(text)}
      </dd>
    </div>`;
  });
  return `<div class="sources">
    <h4>Is the busy line separated from motor traffic?</h4>
    <dl>${rows.join('')}</dl>
  </div>`;
}

/** Returns an aerial photo with the lines on top. */
function aerialHtml(photo, file, name) {
  const barWidth = (100 * SCALE_BAR_M) / photo.width_m;
  return `<div class="photo">
    <img src="${file}" alt="Aerial photo of ${name}">
    <svg viewBox="0 0 ${PHOTO_SIZE_PX.join(' ')}" aria-hidden="true">
      ${photoLinesHtml(photo.paths, 'path')}
      ${photoLinesHtml(photo.others, 'other')}
      ${photoLinesHtml(photo.busy, 'busy')}
    </svg>
    <span class="scale" style="width:${barWidth}%">${SCALE_BAR_M} m</span>
  </div>`;
}

/** Returns one photo with its lines and caption. */
function photoHtml(photo, files) {
  const street = streetsById.get(photo.street);
  const name = `${escapeHtml(street.fr)} / ${escapeHtml(street.nl)}`;
  const estimate = formatNumber(roundTo(street.est, 10));
  const usage =
    photo.road_pct === null
      ? ''
      : `<p><b>${photo.road_pct}% of the Strava trips here are on the road</b>,
          and ${100 - photo.road_pct}% on the path beside it.</p>`;
  return `<figure>
    ${aerialHtml(photo, files[photo.street], name)}
    <figcaption>
      <h3>${name}</h3>
      <p class="small">${escapeHtml(street.section)}</p>
      <p class="small">About ${estimate} cyclists per weekday</p>
      ${usage}
      <p>${escapeHtml(photo.caption)}</p>${sourcesHtml(photo.sources)}
      ${viewsButtonHtml(street)}
      <button data-street="${street.id}">Show on the map</button>
    </figcaption>
  </figure>`;
}

/** Fills the tab with photos, the first time that it opens. */
function fillPhotos() {
  const container = byElementId('photos');
  if (container.childElementCount) return;
  const files = readJson('photo-files');
  const busiestFirst = [...results.photos].sort(
    (a, b) => streetsById.get(b.street).est - streetsById.get(a.street).est,
  );
  container.innerHTML = PHOTO_GROUPS.map(({key, title, text, has}) => {
    const photos = busiestFirst.filter((photo) =>
      has(streetsById.get(photo.street)),
    );
    return `<section class="photo-group" id="${key}">
      <h2>${title}</h2><p>${text}</p>
      <div>${photos.map((photo) => photoHtml(photo, files)).join('')}</div>
    </section>`;
  }).join('');
}

/* ---------- a page per place ---------- */

/** Places that are not on the map, because we count them as separated. */
const leftOut = results.flagged.filter((flag) => !flag.street);
const CERTAINTY = {
  confirmed: 'Street-level photos show it.',
  check: 'Not sure yet. Somebody still has to look on site.',
};
const TREATMENTS = {
  separated: 'We count it as separated, so it is not on the map.',
  not_separated: 'It stays on the map for now, marked as in doubt.',
};
const LOCATOR_SIZE_PX = [300, 190];
const LOCATOR_MARGIN_PX = 26;

/** Combines what is known about a street or a flagged place. */
function findPlace(key) {
  const flag = results.flagged.find(
    (place) => String(place.street ?? place.id) === key,
  );
  const street = streetsById.get(Number(key));
  if (!flag && !street) return null;
  const views = results.views.filter((view) => String(view.place) === key);
  const photo = street ? photoOf(street) : {...flag, others: [], caption: ''};
  return {
    key,
    flag,
    street,
    views,
    photo,
    fr: street ? street.fr : flag.name_fr,
    nl: street ? street.nl : flag.name_nl,
    where: street
      ? describeLocation(street)
      : `${flag.municipality}, ${flag.m} m.`,
    lines: street ? [street.line] : flag.lines,
  };
}

/** Formats a date of which the day, and perhaps the month, is left out. */
const formatMonth = (date) =>
  date.length === 4
    ? date
    : formatDate(date.slice(0, 7), {month: 'long', year: 'numeric'});

/** Draws the street with a number where each photo was taken. */
function locatorHtml({lines, views}) {
  const points = lines.map((line) =>
    Array.from({length: line.length / 2}, (_, i) => [
      line[2 * i],
      line[2 * i + 1],
    ]),
  );
  const all = [...points.flat(), ...views.map((view) => view.xy)];
  const [xs, ys] = [0, 1].map((axis) => all.map((point) => point[axis]));
  const [minX, maxX] = [Math.min(...xs), Math.max(...xs)];
  const [minY, maxY] = [Math.min(...ys), Math.max(...ys)];
  const [boxWidth, boxHeight] = LOCATOR_SIZE_PX;
  const scale = Math.min(
    (boxWidth - 2 * LOCATOR_MARGIN_PX) / Math.max(1, maxX - minX),
    (boxHeight - 2 * LOCATOR_MARGIN_PX) / Math.max(1, maxY - minY),
  );
  const place = ([x, y]) => [
    Math.round(boxWidth / 2 + (x - (minX + maxX) / 2) * scale),
    Math.round(boxHeight / 2 - (y - (minY + maxY) / 2) * scale),
  ];
  const drawn = points
    .map((line) => `<polyline points="${line.map(place).join(' ')}"/>`)
    .join('');
  const dots = views
    .map((view, i) => {
      const [x, y] = place(view.xy);
      return `<g transform="translate(${x} ${y})">
        <circle r="12"/><text dy="5">${i + 1}</text></g>`;
    })
    .join('');
  return `<svg class="locator" viewBox="0 0 ${boxWidth} ${boxHeight}"
    role="img" aria-label="Where the photos were taken along the street">
    ${drawn}${dots}</svg>`;
}

/** Returns the street-level photos of a place. */
function viewsHtml({views, fr}) {
  if (!views.length) {
    return `<p class="none">There are no usable street-level photos of this
      place yet.</p>`;
  }
  const files = readJson('view-files');
  const figures = views.map(
    (view, i) => `<figure>
      <img src="${files[view.file]}" width="960" height="640"
        alt="Street-level photo ${i + 1} of ${escapeHtml(fr)}">
      <figcaption><b>${i + 1}</b> ${formatMonth(view.date)}
        <span>Photo: ${escapeHtml(view.by)}, Panoramax</span></figcaption>
    </figure>`,
  );
  return `<div class="views">${figures.join('')}</div>`;
}

/** Returns why a place was flagged and how we treat it. */
function flagHtml(flag) {
  const evidence = flag.evidence.map(
    ({source, date, text}) =>
      `<li><b>${source}, ${formatMonth(date)}</b> ${escapeHtml(text)}</li>`,
  );
  return `<section class="flag">
    <h2>${flag.street ? 'Why there is doubt' : 'Why it is not on the map'}</h2>
    <dl>
      <div><dt>Brussels Mobility data</dt><dd>${escapeHtml(flag.listed)}</dd></div>
      <div><dt>What we see</dt><dd>${escapeHtml(flag.seen)}</dd></div>
      <div><dt>In our analysis</dt><dd>${TREATMENTS[flag.treated_as]}</dd></div>
    </dl>
    <ul>${evidence.join('')}</ul>
  </section>`;
}

/** Returns the page of one place. */
function placeHtml(place) {
  const {street, flag, photo, key} = place;
  const facts = street
    ? `<p class="fact"><b>${formatNumber(roundTo(street.est, 10))}</b>
        cyclists per weekday, estimated</p>`
    : '';
  const file = readJson('photo-files')[key];
  const name = `${escapeHtml(place.fr)} / ${escapeHtml(place.nl)}`;
  const about = flag ? '' : sourcesHtml(photo.sources ?? {});
  return `<div><button class="back">← Back</button></div>
    <header>
      <div>
        <div class="plate"><h1>
          <span>${escapeHtml(place.fr)}</span>
          <span>${escapeHtml(place.nl)}</span>
        </h1></div>
        <p class="where">${escapeHtml(place.where)}</p>
        ${facts}
        ${street ? `<button data-street="${key}">Show on the map</button>` : ''}
      </div>
      ${place.views.length ? locatorHtml(place) : ''}
    </header>
    ${flag ? flagHtml(flag) : ''}
    <section><h2>At street level</h2>${viewsHtml(place)}</section>
    <section><h2>From above</h2>
      <div class="above">
        ${aerialHtml(photo, file, name)}
        <div>
          <p class="legend"><i class="busy"></i>Busy line (Strava)</p>
          ${
            photo.others.length
              ? '<p class="legend"><i class="other"></i>Other lines (Strava)</p>'
              : ''
          }
          <p class="legend"><i class="path"></i>Separated path (Brussels
            Mobility)</p>
          <p>${escapeHtml(photo.caption)}</p>${about}
        </div>
      </div>
    </section>`;
}

/** Returns one place in the overview of places that are not on the map. */
function leftOutHtml(flag) {
  const place = findPlace(flag.id);
  const view = place.views.at(-1);
  const name = `${escapeHtml(place.fr)} / ${escapeHtml(place.nl)}`;
  const image = view
    ? `<div class="photo">
        <img src="${readJson('view-files')[view.file]}"
          alt="Street-level photo of ${name}"></div>`
    : aerialHtml(place.photo, readJson('photo-files')[place.key], name);
  return `<figure>
    ${image}
    <figcaption>
      <h3>${name}</h3>
      <p class="small">${escapeHtml(place.where)}</p>
      <p><b>Brussels Mobility:</b> ${escapeHtml(flag.listed)}</p>
      <p><b>What we see:</b> ${escapeHtml(flag.seen)}</p>
      <p><b>How sure:</b> ${CERTAINTY[flag.status]}</p>
      <button data-place="${place.key}">See photos and sources</button>
    </figcaption>
  </figure>`;
}

/** Fills the tab with places not on the map, the first time that it opens. */
function fillLeftOut() {
  const container = byElementId('left-out');
  if (container.childElementCount) return;
  container.innerHTML = leftOut.map(leftOutHtml).join('');
}

/* ---------- tabs ---------- */

const TABS = ['map', 'photos', 'others'];
/** How far each tab was scrolled when the visitor left it. */
const scrollPositions = {map: 0, photos: 0, others: 0};
let currentTab = 'map';
/** Key of the place whose page is open, or null. */
let openPlace = null;

/** Shows the page of a place, or the current tab when there is none. */
function updateViews() {
  for (const tab of TABS) {
    const isCurrent = tab === currentTab;
    byElementId(`view-${tab}`).hidden = !isCurrent || openPlace !== null;
    const button = byElementId(`tab-${tab}`);
    button.setAttribute('aria-selected', isCurrent);
    button.tabIndex = isCurrent ? 0 : -1;
  }
  byElementId('view-place').hidden = openPlace === null;
  window.scrollTo(0, openPlace === null ? scrollPositions[currentTab] : 0);
  updateStep();
}

/** Remembers how far the tab was scrolled. */
function saveScroll() {
  if (openPlace === null) scrollPositions[currentTab] = window.scrollY;
}

/** Opens a tab where the visitor left it. */
function showTab(name) {
  if (name === currentTab && openPlace === null) return;
  saveScroll();
  currentTab = name;
  if (openPlace !== null) {
    openPlace = null;
    history.pushState(null, '', location.pathname + location.search);
  }
  if (name === 'photos') fillPhotos();
  if (name === 'others') fillLeftOut();
  updateViews();
}

/** Opens or closes the page of a place, to match the address. */
function followAddress() {
  const match = location.hash.match(/^#place-([\w-]+)$/);
  const place = match && findPlace(match[1]);
  if ((place ? place.key : null) === openPlace) return;
  saveScroll();
  openPlace = place ? place.key : null;
  if (place) byElementId('view-place').innerHTML = placeHtml(place);
  updateViews();
  if (place) byElementId('view-place').querySelector('.back').focus();
}

/** Opens the map with one street selected. */
function showOnMap(street) {
  showTab('map');
  byElementId('explore').scrollIntoView();
  updateStep();
  // A filter could hide the street.
  state.municipality = '';
  byElementId('mun').value = '';
  state.types[street.type] = true;
  byElementId(`t-${street.type}`).checked = true;
  updateStreetMenu();
  selectStreet(street);
}

/** Opens what a button in one of the pages asks for. */
function followButton(event) {
  const button = event.target.closest('button');
  if (!button) return;
  if (button.dataset.place) {
    // The browser would scroll back before the tab is visible again.
    history.scrollRestoration = 'manual';
    location.hash = `place-${button.dataset.place}`;
  } else if (button.dataset.street) {
    showOnMap(streetsById.get(Number(button.dataset.street)));
  } else if (button.classList.contains('back')) {
    showTab(currentTab);
  }
}

/** Connects the tabs and the controls of the photos. */
function connectTabs() {
  for (const tab of TABS) {
    byElementId(`tab-${tab}`).addEventListener('click', () => showTab(tab));
  }
  byElementId('bar').addEventListener('keydown', (event) => {
    const step = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (!step) return;
    const next = TABS.indexOf(currentTab) + step + TABS.length;
    showTab(TABS[next % TABS.length]);
    byElementId(`tab-${currentTab}`).focus();
  });
  byElementId('show-lines').addEventListener('change', (event) => {
    byElementId('photos').classList.toggle('no-lines', !event.target.checked);
  });
  for (const id of ['photos', 'left-out', 'view-place', 'card']) {
    byElementId(id).addEventListener('click', followButton);
  }
  window.addEventListener('hashchange', followAddress);
  window.addEventListener('popstate', followAddress);
}

/* ---------- numbers in the text ---------- */

/** Writes a date such as 2024-09-30 or 2024-09 in words. */
function formatDate(text, options) {
  const date = new Date(`${text}${text.length === 7 ? '-01' : ''}T12:00`);
  return date.toLocaleDateString('en-GB', options);
}

/** Fills in all results, so that none are typed into the page. */
function fillNumbers() {
  const {meta} = results;
  const inHundreds = (value) => formatNumber(roundTo(value, 100));
  const month = {month: 'long', year: 'numeric'};
  const countType = (name) =>
    streets.filter((street) => street.type === name).length;
  const values = {
    clearCount: countType('missing') + countType('independent'),
    besideCount: countType('beside'),
    doubtCount: countType('doubt'),
    leftOutCount: leftOut.length,
    pathKm: meta.km_infra,
    allKm: meta.km_streets,
    missingKm: meta.km_missing,
    independentKm: meta.km_independent,
    besideKm: meta.km_beside,
    doubtKm: meta.km_doubt,
    storyStrava: formatNumber(storyStreet.strava),
    storyEstimate: inHundreds(storyStreet.est),
    storyLow: inHundreds(storyStreet.low),
    storyHigh: inHundreds(storyStreet.high),
    topCounter: inHundreds(busiestCounter.day),
    networkError: meta.network_error_pct,
    lineError: meta.line_error_pct,
    closeCount: meta.close_without_counter,
    firstMonth: formatDate(meta.months[0], month),
    lastMonth: formatDate(meta.months[1], month),
    exported: formatDate(meta.exported, {day: 'numeric', ...month}),
  };
  for (const element of document.querySelectorAll('[data-value]')) {
    const value = values[element.dataset.value];
    if (value === undefined) {
      throw new Error(`No result for ${element.dataset.value}`);
    }
    element.textContent = value;
  }
}

/** Starts the page. */
function main() {
  byElementId('nojs').hidden = true;
  fillNumbers();
  fillTypeFilter();
  fillMunicipalityMenu();
  updateStreetMenu();
  updateUnit();
  connectControls();
  connectPointer();
  connectTabs();
  resize();
  updateStep();
  followAddress();
  new ResizeObserver(resize).observe(stage);
  new IntersectionObserver(([entry]) => {
    isStageVisible = entry.isIntersecting;
    lastFrameMs = performance.now();
    if (isStageVisible) requestFrame();
  }).observe(stage);
  window.addEventListener('scroll', updateStep, {passive: true});
}

main();
