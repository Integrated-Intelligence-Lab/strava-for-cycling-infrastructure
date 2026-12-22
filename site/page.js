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
  ink: '#1B2A4A',
};
const DOT_BANDS = {missing: '#FAE6DA', independent: '#DFE7F6'};
const TYPE_NAMES = {
  missing: 'Missing links',
  independent: 'Independent busy streets',
};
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
  types: {missing: true, independent: true},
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

/** Builds the card of a street. */
function cardHtml(street) {
  const activeClass = (measure) => (state.measure === measure ? 'on' : '');
  const type =
    street.type === 'missing'
      ? '<b>Missing link:</b> it joins two existing separated paths.'
      : '<b>Independent busy street:</b> it is not connected to separated ' +
        'paths at both ends.';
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
    title: 'Clear cases',
    text:
      'On these streets the busy line is the road itself. Cyclists are not ' +
      'separated from motor traffic. A painted lane, a bus lane or a cycle ' +
      'street does not change that.',
  },
  {
    key: 'beside',
    title: 'A separated path beside it, but people ride on the road',
    text:
      'Brussels Mobility lists a separated path within 10 metres of these ' +
      'streets. Strava still records many riders on the road itself. Dotted ' +
      'lines are the other places where Strava records riders.',
  },
  {
    key: 'doubt',
    title: 'Doubtful cases',
    text:
      'The data of Brussels Mobility decide which streets are in the list. ' +
      'The photo and OpenStreetMap are only a check, and here at least one ' +
      'of them suggests that cyclists are already away from motor traffic.',
  },
];
const SOURCE_ANSWERS = {yes: 'Yes', partly: 'Partly', no: 'No'};
const PHOTO_SOURCES = [
  {key: 'mobility', name: 'Brussels Mobility', role: 'decides'},
  {key: 'photo', name: 'Aerial photo', role: 'check'},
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
  const rows = PHOTO_SOURCES.map(({key, name, role}) => {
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
  const barWidth = (100 * SCALE_BAR_M) / photo.width_m;
  return `<figure>
    <div class="photo">
      <img src="${files[photo.street]}" alt="Aerial photo of ${name}">
      <svg viewBox="0 0 ${PHOTO_SIZE_PX.join(' ')}" aria-hidden="true">
        ${photoLinesHtml(photo.paths, 'path')}
        ${photoLinesHtml(photo.others, 'other')}
        ${photoLinesHtml(photo.busy, 'busy')}
      </svg>
      <span class="scale" style="width:${barWidth}%">${SCALE_BAR_M} m</span>
    </div>
    <figcaption>
      <h3>${name}</h3>
      <p class="small">${escapeHtml(street.section)}</p>
      <p class="small">About ${estimate} cyclists per weekday</p>
      ${usage}
      <p>${escapeHtml(photo.caption)}</p>${sourcesHtml(photo.sources)}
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
  container.innerHTML = PHOTO_GROUPS.map(({key, title, text}) => {
    const photos = busiestFirst.filter((photo) => photo.group === key);
    return `<section class="photo-group" id="${key}">
      <h2>${title}</h2><p>${text}</p>
      <div>${photos.map((photo) => photoHtml(photo, files)).join('')}</div>
    </section>`;
  }).join('');
}

/* ---------- tabs ---------- */

const VIEWS = ['map', 'photos'];
/** How far each tab was scrolled when the visitor left it. */
const scrollPositions = {map: 0, photos: 0};
let currentTab = 'map';

/** Opens a tab where the visitor left it. */
function showTab(name) {
  if (name === currentTab) return;
  scrollPositions[currentTab] = window.scrollY;
  currentTab = name;
  if (name === 'photos') fillPhotos();
  for (const view of VIEWS) {
    const isOpen = view === name;
    byElementId(`view-${view}`).hidden = !isOpen;
    const tab = byElementId(`tab-${view}`);
    tab.setAttribute('aria-selected', isOpen);
    tab.tabIndex = isOpen ? 0 : -1;
  }
  window.scrollTo(0, scrollPositions[name]);
  updateStep();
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

/** Connects the tabs and the controls of the photos. */
function connectTabs() {
  for (const view of VIEWS) {
    byElementId(`tab-${view}`).addEventListener('click', () => showTab(view));
  }
  byElementId('bar').addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    showTab(VIEWS.find((view) => view !== currentTab));
    byElementId(`tab-${currentTab}`).focus();
  });
  byElementId('show-lines').addEventListener('change', (event) => {
    byElementId('photos').classList.toggle('no-lines', !event.target.checked);
  });
  byElementId('photos').addEventListener('click', (event) => {
    const button = event.target.closest('[data-street]');
    if (button) showOnMap(streetsById.get(Number(button.dataset.street)));
  });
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
  const countPhotos = (group) =>
    results.photos.filter((photo) => photo.group === group).length;
  const values = {
    clearCount: countPhotos('clear'),
    besideCount: countPhotos('beside'),
    doubtCount: countPhotos('doubt'),
    pathKm: meta.km_infra,
    allKm: Math.round(meta.km_missing + meta.km_independent),
    missingKm: meta.km_missing,
    independentKm: meta.km_independent,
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
  new ResizeObserver(resize).observe(stage);
  new IntersectionObserver(([entry]) => {
    isStageVisible = entry.isIntersecting;
    lastFrameMs = performance.now();
    if (isStageVisible) requestFrame();
  }).observe(stage);
  window.addEventListener('scroll', updateStep, {passive: true});
}

main();
