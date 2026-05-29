/* RouteWise — frontend script */

// ===== Constants =====
const DAY_COLORS = [
  '#A75D2C', '#4A7C59', '#C8852A', '#1F4068', '#7B5EA7', '#2A8C8C', '#8C4A2A'
];

const TILE_URL = 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png';
const TILE_ATTR = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/">CARTO</a>';

// ===== State =====
let map = null;
let currentItinerary = null;
let activeDayFilter = 'all';
let markers = {};       // { attraction_id: marker }
let routeLines = {};    // { day_number: polyline }
let currentRequest = null; // for exclude flow

// ===== Init =====
function initMap() {
  map = L.map('map', {
    zoomControl: true,
    attributionControl: true,
  }).setView([39.9526, -75.1652], 13);

  L.tileLayer(TILE_URL, { attribution: TILE_ATTR, maxZoom: 19 }).addTo(map);
}

function setDefaultDate() {
  const today = new Date();
  const iso = today.toISOString().split('T')[0];
  document.getElementById('startDate').value = iso;
}

// ===== Helpers =====
function dayColor(dayNumber) {
  return DAY_COLORS[(dayNumber - 1) % DAY_COLORS.length];
}

function makeSvgIcon(number, color) {
  const svg = `
    <svg xmlns="http://www.w3.org/2000/svg" width="30" height="36" viewBox="0 0 30 36">
      <path d="M15 0C6.72 0 0 6.72 0 15c0 11.25 15 21 15 21S30 26.25 30 15C30 6.72 23.28 0 15 0z"
            fill="${color}" stroke="white" stroke-width="2"/>
      <text x="15" y="20" text-anchor="middle" fill="white"
            font-family="'JetBrains Mono', monospace" font-size="11" font-weight="700">${number}</text>
    </svg>`;
  return L.divIcon({
    html: svg,
    className: '',
    iconSize: [30, 36],
    iconAnchor: [15, 36],
    popupAnchor: [0, -36],
  });
}

function clearMap() {
  Object.values(markers).forEach(m => map.removeLayer(m));
  Object.values(routeLines).forEach(l => map.removeLayer(l));
  markers = {};
  routeLines = {};
}

// ===== Render itinerary on map =====
function renderMap(itinerary, filterDay = 'all') {
  clearMap();

  const days = filterDay === 'all'
    ? itinerary.days
    : itinerary.days.filter(d => d.day_number === filterDay);

  const allLatLng = [];

  days.forEach(day => {
    const color = dayColor(day.day_number);
    const coords = [];

    day.attractions.forEach((attr, idx) => {
      const ll = [attr.lat, attr.lng];
      allLatLng.push(ll);
      coords.push(ll);

      const globalNum = idx + 1;
      const icon = makeSvgIcon(globalNum, color);
      const marker = L.marker(ll, { icon })
        .addTo(map)
        .bindPopup(`
          <div style="font-family:'Manrope',sans-serif; min-width:180px;">
            <strong style="font-family:'Fraunces',serif; font-size:15px;">${attr.name}</strong><br>
            <span style="font-size:12px; color:#5C5751;">${attr.arrival_time} – ${attr.departure_time}</span><br>
            <span style="font-size:11px; color:#5C5751; text-transform:capitalize;">${attr.category}</span>
            <span style="font-size:11px; color:#5C5751;"> · ★ ${attr.rating}</span>
            ${attr.description ? `<p style="font-size:12px; margin-top:6px; color:#5C5751;">${attr.description}</p>` : ''}
          </div>
        `);

      // Click on map marker highlights card
      marker.on('click', () => highlightCard(attr.id));
      markers[attr.id] = marker;
    });

    // Route polyline
    if (coords.length > 1) {
      const line = L.polyline(coords, {
        color,
        weight: 4,
        opacity: 0.7,
        dashArray: '6, 6',
      }).addTo(map);
      routeLines[day.day_number] = line;
    }
  });

  if (allLatLng.length > 0) {
    map.fitBounds(L.latLngBounds(allLatLng).pad(0.1));
  }
}

// ===== Render legend =====
function renderLegend(itinerary) {
  const legend = document.getElementById('mapLegend');
  const items = document.getElementById('legendItems');
  items.innerHTML = '';

  itinerary.days.forEach(day => {
    const color = dayColor(day.day_number);
    const item = document.createElement('div');
    item.className = 'legend-item';
    item.innerHTML = `<span class="legend-dot" style="background:${color}"></span> Day ${day.day_number}`;
    item.addEventListener('click', () => {
      activeDayFilter = day.day_number;
      renderMap(currentItinerary, activeDayFilter);
      renderDayPills(itinerary);
      renderDays(itinerary);
    });
    items.appendChild(item);
  });

  legend.hidden = false;
}

// ===== Render day filter pills =====
function renderDayPills(itinerary) {
  const container = document.getElementById('dayPills');
  container.innerHTML = '';

  const allPill = document.createElement('button');
  allPill.className = 'day-pill' + (activeDayFilter === 'all' ? ' active' : '');
  allPill.textContent = 'All days';
  allPill.style.setProperty('--day-color', '#1F2421');
  if (activeDayFilter === 'all') allPill.style.background = '#1F2421';
  allPill.addEventListener('click', () => {
    activeDayFilter = 'all';
    renderMap(currentItinerary, 'all');
    renderDayPills(itinerary);
    renderDays(itinerary);
  });
  container.appendChild(allPill);

  itinerary.days.forEach(day => {
    const color = dayColor(day.day_number);
    const pill = document.createElement('button');
    pill.className = 'day-pill' + (activeDayFilter === day.day_number ? ' active' : '');
    pill.textContent = `Day ${day.day_number}`;
    pill.style.setProperty('--day-color', color);
    if (activeDayFilter === day.day_number) pill.style.background = color;
    pill.addEventListener('click', () => {
      activeDayFilter = day.day_number;
      renderMap(currentItinerary, day.day_number);
      renderDayPills(itinerary);
      renderDays(itinerary);
    });
    container.appendChild(pill);
  });
}

// ===== Render day list =====
function renderDays(itinerary) {
  const container = document.getElementById('daysContainer');
  container.innerHTML = '';

  const days = activeDayFilter === 'all'
    ? itinerary.days
    : itinerary.days.filter(d => d.day_number === activeDayFilter);

  days.forEach(day => {
    const color = dayColor(day.day_number);
    const block = document.createElement('div');
    block.className = 'day-block';
    block.dataset.day = day.day_number;
    block.style.setProperty('--day-color', color);

    const heading = document.createElement('h3');
    heading.className = 'day-heading';
    heading.textContent = `Day ${day.day_number}  —  ${day.date}`;

    const stats = document.createElement('div');
    stats.className = 'day-stats';
    stats.textContent = `${day.stats.total_attractions} stops · ${day.stats.total_travel_minutes} min travel · ~$${day.stats.estimated_cost}`;

    block.appendChild(heading);
    block.appendChild(stats);

    day.attractions.forEach((attr, idx) => {
      block.appendChild(buildAttractionCard(attr, idx + 1, color, day));
    });

    container.appendChild(block);
  });
}

function buildAttractionCard(attr, number, color, day) {
  const card = document.createElement('div');
  card.className = 'attraction-card';
  card.dataset.id = attr.id;
  card.style.setProperty('--day-color', color);

  const header = document.createElement('div');
  header.className = 'attraction-card-header';

  const numBadge = document.createElement('div');
  numBadge.className = 'attraction-number';
  numBadge.style.background = color;
  numBadge.textContent = number;

  const info = document.createElement('div');
  info.className = 'attraction-info';

  const name = document.createElement('div');
  name.className = 'attraction-name';
  name.textContent = attr.name;

  const meta = document.createElement('div');
  meta.className = 'attraction-meta';

  const time = document.createElement('span');
  time.className = 'time-badge';
  time.textContent = `${attr.arrival_time} – ${attr.departure_time}`;

  const cat = document.createElement('span');
  cat.className = 'category-chip';
  cat.textContent = attr.category.replace('_', ' ');

  const rating = document.createElement('span');
  rating.className = 'time-badge';
  rating.textContent = `★ ${attr.rating}`;

  meta.appendChild(time);
  meta.appendChild(cat);
  meta.appendChild(rating);
  info.appendChild(name);
  info.appendChild(meta);
  header.appendChild(numBadge);
  header.appendChild(info);

  if (attr.travel_time_from_previous > 0) {
    const travelNote = document.createElement('div');
    travelNote.className = 'travel-note';
    travelNote.textContent = `↑ ${attr.travel_time_from_previous} min travel`;
    card.appendChild(header);
    card.appendChild(travelNote);
  } else {
    card.appendChild(header);
  }

  if (attr.description) {
    const desc = document.createElement('div');
    desc.className = 'attraction-desc';
    desc.textContent = attr.description;
    card.appendChild(desc);
  }

  // Exclude button
  const excludeBtn = document.createElement('button');
  excludeBtn.className = 'btn-exclude';
  excludeBtn.title = 'Remove and replace';
  excludeBtn.textContent = '✕';
  excludeBtn.addEventListener('click', e => {
    e.stopPropagation();
    handleExclude(attr.id, day.day_number);
  });
  card.appendChild(excludeBtn);

  // Click to expand / pan map
  card.addEventListener('click', () => {
    card.classList.toggle('expanded');
    panToMarker(attr.id);
  });

  return card;
}

// ===== Highlight card from map click =====
function highlightCard(attractionId) {
  document.querySelectorAll('.attraction-card').forEach(c => c.classList.remove('highlighted'));
  const card = document.querySelector(`.attraction-card[data-id="${attractionId}"]`);
  if (card) {
    card.classList.add('highlighted');
    card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function panToMarker(attractionId) {
  const marker = markers[attractionId];
  if (marker) {
    map.panTo(marker.getLatLng(), { animate: true });
    marker.openPopup();
  }
}

// ===== Exclude and regenerate =====
async function handleExclude(attractionId, dayNumber) {
  if (!currentRequest) return;

  const existingIds = collectAllAttractionIds();
  existingIds.add(attractionId);

  const payload = {
    profile_text: currentRequest.profile_text,
    city: currentRequest.city,
    day_number: dayNumber,
    excluded_ids: Array.from(existingIds),
    days_total: currentRequest.days,
    daily_budget: currentRequest.daily_budget,
    pace: currentRequest.pace,
    start_date: currentRequest.start_date,
  };

  try {
    showLoading(true);
    const res = await fetch('/api/exclude', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Failed to regenerate day');

    // Update itinerary
    const dayIdx = currentItinerary.days.findIndex(d => d.day_number === dayNumber);
    if (dayIdx !== -1) {
      currentItinerary.days[dayIdx] = data.day;
    }

    renderMap(currentItinerary, activeDayFilter);
    renderDayPills(currentItinerary);
    renderDays(currentItinerary);
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    showLoading(false);
  }
}

function collectAllAttractionIds() {
  const ids = new Set();
  if (!currentItinerary) return ids;
  currentItinerary.days.forEach(day => {
    day.attractions.forEach(a => ids.add(a.id));
  });
  return ids;
}

// ===== Generate =====
document.addEventListener('DOMContentLoaded', () => {
  initMap();
  setDefaultDate();

  document.getElementById('tripForm').addEventListener('submit', async e => {
    e.preventDefault();
    await generateItinerary();
  });

  document.getElementById('backBtn').addEventListener('click', () => {
    showForm();
  });
});

async function generateItinerary() {
  const profileText = document.getElementById('profileText').value.trim();
  const city = document.getElementById('city').value.trim() || 'Philadelphia';
  const days = parseInt(document.getElementById('days').value);
  const pace = document.getElementById('pace').value;
  const budget = parseFloat(document.getElementById('budget').value);
  const startDate = document.getElementById('startDate').value;

  if (!profileText) {
    alert('Please describe yourself and your travel preferences.');
    return;
  }

  currentRequest = {
    profile_text: profileText,
    city,
    days,
    daily_budget: budget,
    pace,
    start_date: startDate || null,
  };

  const btn = document.getElementById('generateBtn');
  btn.classList.add('loading');
  showLoading(true);

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(currentRequest),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Generation failed');

    currentItinerary = data.itinerary;
    activeDayFilter = 'all';

    showItinerary(data.itinerary);
  } catch (err) {
    alert('Error generating itinerary: ' + err.message);
  } finally {
    btn.classList.remove('loading');
    showLoading(false);
  }
}

function showItinerary(itinerary) {
  document.getElementById('formSection').hidden = true;
  document.getElementById('itinerarySection').hidden = false;

  const city = currentRequest ? currentRequest.city : itinerary.city;
  document.getElementById('itineraryTitle').textContent = `${city} · ${itinerary.metrics.num_days} days`;

  renderDayPills(itinerary);
  renderDays(itinerary);
  renderMap(itinerary, 'all');
  renderLegend(itinerary);
}

function showForm() {
  document.getElementById('formSection').hidden = false;
  document.getElementById('itinerarySection').hidden = true;
  document.getElementById('mapLegend').hidden = true;
  clearMap();
  currentItinerary = null;
  currentRequest = null;
  activeDayFilter = 'all';
}

function showLoading(visible) {
  document.getElementById('loadingOverlay').hidden = !visible;
}
