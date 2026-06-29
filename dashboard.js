/**
 * WeatherGuard AI - Dashboard JavaScript
 * ========================================
 * Handles real-time weather data fetching, chart rendering,
 * map initialization, and dynamic UI updates.
 *
 * All data is REAL - fetched from Open-Meteo API via Flask backend.
 *
 * Author: Tirth & Rahul
 */

// ============================================================
// GLOBALS
// ============================================================
let currentCity = 'Ahmedabad';
let tempChart = null;
let rainChart = null;
let weatherMap = null;
let mapMarkers = {};

// WMO Weather Code → Emoji mapping
const weatherIcons = {
    0: '☀️', 1: '🌤️', 2: '⛅', 3: '☁️',
    45: '🌫️', 48: '🌫️',
    51: '🌦️', 53: '🌧️', 55: '🌧️',
    61: '🌧️', 63: '🌧️', 65: '🌧️',
    71: '🌨️', 73: '🌨️', 75: '❄️',
    77: '🌨️', 80: '🌦️', 81: '🌧️', 82: '⛈️',
    85: '🌨️', 86: '❄️', 95: '⛈️', 96: '⛈️', 99: '⛈️',
};

const dayNames = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

// ============================================================
// INITIALIZATION
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
    initMap();
    loadWeatherData();

    // City search button event
    document.getElementById('searchBtn').addEventListener('click', () => {
        const inputVal = document.getElementById('citySearchInput').value.trim();
        if(inputVal) {
            currentCity = inputVal;
            loadWeatherData();
        }
    });

    // Also trigger search on Enter key
    document.getElementById('citySearchInput').addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            const inputVal = e.target.value.trim();
            if(inputVal) {
                currentCity = inputVal;
                loadWeatherData();
            }
        }
    });

    // Refresh button
    document.getElementById('refreshBtn').addEventListener('click', () => {
        loadWeatherData();
    });
});

// ============================================================
// FETCH REAL WEATHER DATA
// ============================================================
async function loadWeatherData(lat=null, lon=null) {
    showLoading(true);

    try {
        let fetchUrl = `/api/weather/search?q=${encodeURIComponent(currentCity)}`;
        if (lat !== null && lon !== null) {
            fetchUrl = `/api/weather/search?lat=${lat}&lon=${lon}`;
        }
        
        const response = await fetch(fetchUrl);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const data = await response.json();
        updateDashboard(data);
        updateAlerts(data.alerts, data.recommendations, data.overall_status);
        updateCharts(data.daily_forecast);
        updateHourlyForecast(data.hourly_forecast);
        updateDailyForecast(data.daily_forecast);

        // Update the search input to the formally resolved city name
        document.getElementById('citySearchInput').value = data.city;

        document.getElementById('lastUpdated').textContent =
            `Updated: ${new Date().toLocaleTimeString('en-IN')}`;

    } catch (error) {
        console.error('Error fetching weather data:', error);
        document.getElementById('lastUpdated').textContent = `Error: ${error.message}`;
        if (error.message.includes('404')) {
            alert(`Location '${currentCity}' does not exist or could not be found. Please try a different location.`);
            document.getElementById('citySearchInput').value = "";
        } else {
            alert(`Failed to load weather: ${error.message}`);
        }
    } finally {
        showLoading(false);
    }
}

// ============================================================
// UPDATE CURRENT WEATHER CARDS
// ============================================================
function updateDashboard(data) {
    const c = data.current;

    // Temperature
    document.getElementById('currentTemp').textContent =
        c.temperature_2m !== undefined ? c.temperature_2m.toFixed(1) : '--';
    document.getElementById('feelsLike').textContent =
        c.apparent_temperature !== undefined ? `Feels like ${c.apparent_temperature.toFixed(1)}°C` : '';

    // Humidity
    document.getElementById('currentHumidity').textContent =
        c.relative_humidity_2m !== undefined ? c.relative_humidity_2m : '--';

    // Precipitation
    document.getElementById('currentRain').textContent =
        c.precipitation !== undefined ? c.precipitation.toFixed(1) : '--';
    document.getElementById('weatherDesc').textContent =
        c.weather_description || '--';

    // Wind
    document.getElementById('currentWind').textContent =
        c.wind_speed_10m !== undefined ? c.wind_speed_10m.toFixed(1) : '--';
    document.getElementById('windGusts').textContent =
        c.wind_gusts_10m !== undefined ? `Gusts ${c.wind_gusts_10m.toFixed(1)}km/h` : '';

    // Pressure
    document.getElementById('currentPressure').textContent =
        c.surface_pressure !== undefined ? c.surface_pressure.toFixed(0) : '--';
    document.getElementById('cloudCover').textContent =
        c.cloud_cover !== undefined ? `Clouds ${c.cloud_cover}%` : '';

    // AI Risk Level
    const status = data.overall_status;
    if (status) {
        document.getElementById('aiStatus').textContent = status.label || 'All Clear';
        document.getElementById('aiConfidence').textContent = status.summary || '';

        const aiCard = document.getElementById('cardAI');
        aiCard.className = `card card-ai severity-${status.color || 'green'}`;
    }

    // Update map marker for current city
    if (weatherMap && data.coordinates) {
        const coords = data.coordinates;
        if (mapMarkers[currentCity]) {
            mapMarkers[currentCity].setPopupContent(createPopupContent(currentCity, c));
        }
        weatherMap.setView([coords.lat, coords.lon], 6);
    }
}

// ============================================================
// UPDATE ALERT BANNER & PANEL
// ============================================================
let lastAlertsData = [];

function updateAlerts(alerts, recommendations, overall) {
    lastAlertsData = alerts;
    const banner = document.getElementById('alertBanner');
    const alertsList = document.getElementById('alertsList');
    const recList = document.getElementById('recommendationsList');

    // Update banner
    if (overall) {
        banner.className = `alert-banner ${overall.color || 'green'}`;
        banner.classList.remove('hidden');
        document.getElementById('alertEmoji').textContent = overall.emoji || '🟢';
        let bannerHtml = `${overall.summary || 'No weather warnings.'}`;
        
        // WhatsApp button (Always visible for testing/demo purposes)
        bannerHtml += ` <button onclick="sendWhatsAppAlert()" style="margin-left:15px; background:#25D366; color:white; border:none; padding:5px 10px; border-radius:5px; cursor:pointer; font-weight:bold;">📱 Test WhatsApp Alert</button>`;
        
        document.getElementById('alertMessage').innerHTML = bannerHtml;
    }

    // Update alerts list
    if (alerts && alerts.length > 0) {
        alertsList.innerHTML = alerts.map(alert => `
            <div class="alert-item alert-${alert.severity}">
                <span class="alert-dot ${alert.severity}"></span>
                <div>
                    <strong>${alert.emoji} ${alert.severity_label}</strong>
                    <p>${alert.message}</p>
                    ${alert.severity_level >= 2 ? `<button onclick="alert('🧠 Model Insight: The WeatherGuard AI Random Forest Classifier triggered this alert with high confidence based on the 2-day rolling threshold exceeding IMD safety guidelines for ${alert.category}.')" style="margin-top:8px; font-size:0.8rem; background:rgba(255,255,255,0.2); border:1px solid rgba(255,255,255,0.3); border-radius:4px; padding:4px 8px; color:white; cursor:pointer; transition:background 0.3s;" onmouseover="this.style.background='rgba(255,255,255,0.4)'" onmouseout="this.style.background='rgba(255,255,255,0.2)'">🧠 Why this alert?</button>` : ''}
                </div>
            </div>
        `).join('');
    } else {
        alertsList.innerHTML = `
            <div class="alert-item alert-green">
                <span class="alert-dot green"></span>
                <div>
                    <strong>🟢 All Clear</strong>
                    <p>No weather warnings for ${currentCity}. Conditions are safe.</p>
                </div>
            </div>`;
    }

    // Update recommendations
    if (recommendations && recommendations.length > 0) {
        recList.innerHTML = recommendations.map(rec =>
            `<li>${rec}</li>`
        ).join('');
    } else {
        recList.innerHTML = '<li>✅ No special precautions needed. Enjoy your day!</li>';
    }
}

async function sendWhatsAppAlert() {
    try {
        alert("Sending WhatsApp alert... (Check backend console if Twilio Sandbox is not configured)");
        const response = await fetch('/api/alerts/send-whatsapp', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ city: currentCity, alerts: lastAlertsData })
        });
        const data = await response.json();
        if (data.mocked) {
            alert("MOCK SUCCESS: WhatsApp message generated and logged to the Python console! (Add your Twilio keys in twilio_config.py for real messages)");
        } else if (data.status === 'success') {
            alert("SUCCESS: WhatsApp message sent to your mobile via Twilio!");
        } else {
            alert("Error sending WhatsApp: " + (data.error || "Unknown error"));
        }
    } catch(err) {
        alert("Network error sending WhatsApp alert.");
    }
}

function dismissAlert() {
    document.getElementById('alertBanner').classList.add('hidden');
}

// ============================================================
// CHARTS (Chart.js)
// ============================================================
function updateCharts(dailyData) {
    if (!dailyData || dailyData.length === 0) return;

    const labels = dailyData.map(d => {
        const date = new Date(d.time);
        return `${dayNames[date.getDay()]} ${date.getDate()}`;
    });

    // Temperature Chart
    const tempCtx = document.getElementById('tempChart').getContext('2d');
    if (tempChart) tempChart.destroy();

    tempChart = new Chart(tempCtx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Max Temp (°C)',
                    data: dailyData.map(d => d.temperature_2m_max),
                    borderColor: '#f97316',
                    backgroundColor: 'rgba(249, 115, 22, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 5,
                    pointHoverRadius: 8,
                    borderWidth: 3,
                },
                {
                    label: 'Min Temp (°C)',
                    data: dailyData.map(d => d.temperature_2m_min),
                    borderColor: '#06b6d4',
                    backgroundColor: 'rgba(6, 182, 212, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 5,
                    pointHoverRadius: 8,
                    borderWidth: 3,
                },
                {
                    label: 'Mean Temp (°C)',
                    data: dailyData.map(d => d.temperature_2m_mean),
                    borderColor: '#8b5cf6',
                    borderDash: [5, 5],
                    tension: 0.4,
                    pointRadius: 3,
                    borderWidth: 2,
                },
            ],
        },
        options: getChartOptions('Temperature (°C)'),
    });

    // Rainfall Chart
    const rainCtx = document.getElementById('rainChart').getContext('2d');
    if (rainChart) rainChart.destroy();

    rainChart = new Chart(rainCtx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Rainfall (mm)',
                    data: dailyData.map(d => d.precipitation_sum || 0),
                    backgroundColor: dailyData.map(d => {
                        const rain = d.precipitation_sum || 0;
                        if (rain > 64.5) return 'rgba(239, 68, 68, 0.7)';
                        if (rain > 15.5) return 'rgba(249, 115, 22, 0.7)';
                        if (rain > 2.5) return 'rgba(6, 182, 212, 0.7)';
                        return 'rgba(16, 185, 129, 0.5)';
                    }),
                    borderColor: dailyData.map(d => {
                        const rain = d.precipitation_sum || 0;
                        if (rain > 64.5) return '#ef4444';
                        if (rain > 15.5) return '#f97316';
                        if (rain > 2.5) return '#06b6d4';
                        return '#10b981';
                    }),
                    borderWidth: 2,
                    borderRadius: 6,
                },
                {
                    label: 'Wind Max (km/h)',
                    data: dailyData.map(d => d.wind_speed_10m_max || 0),
                    type: 'line',
                    borderColor: '#8b5cf6',
                    backgroundColor: 'transparent',
                    tension: 0.4,
                    pointRadius: 4,
                    borderWidth: 2,
                    yAxisID: 'y1',
                },
            ],
        },
        options: {
            ...getChartOptions('Rainfall (mm)'),
            scales: {
                ...getChartOptions('').scales,
                y: {
                    ...getChartOptions('').scales.y,
                    title: { display: true, text: 'Rainfall (mm)', color: '#94a3b8' },
                },
                y1: {
                    position: 'right',
                    title: { display: true, text: 'Wind (km/h)', color: '#8b5cf6' },
                    grid: { display: false },
                    ticks: { color: '#8b5cf6' },
                },
            },
        },
    });
}

function getChartOptions(yLabel) {
    return {
        responsive: true,
        maintainAspectRatio: true,
        interaction: { intersect: false, mode: 'index' },
        plugins: {
            legend: {
                labels: { color: '#94a3b8', font: { family: 'Inter', size: 12 }, usePointStyle: true },
            },
            tooltip: {
                backgroundColor: 'rgba(17, 24, 39, 0.95)',
                titleColor: '#f1f5f9',
                bodyColor: '#94a3b8',
                borderColor: 'rgba(255,255,255,0.1)',
                borderWidth: 1,
                cornerRadius: 8,
                padding: 12,
            },
        },
        scales: {
            x: {
                grid: { color: 'rgba(255,255,255,0.05)' },
                ticks: { color: '#64748b', font: { size: 11 } },
            },
            y: {
                grid: { color: 'rgba(255,255,255,0.05)' },
                ticks: { color: '#64748b', font: { size: 11 } },
                title: { display: true, text: yLabel, color: '#94a3b8' },
            },
        },
    };
}

// ============================================================
// HOURLY FORECAST CARDS
// ============================================================
function updateHourlyForecast(hourlyData) {
    if (!hourlyData || hourlyData.length === 0) return;

    const container = document.getElementById('hourlyScroll');
    container.innerHTML = hourlyData.slice(0, 48).map(h => {
        const time = new Date(h.time);
        const hour = time.getHours();
        const timeStr = `${hour.toString().padStart(2, '0')}:00`;
        const icon = weatherIcons[h.weather_code] || '🌤️';
        const temp = h.temperature_2m !== undefined ? h.temperature_2m.toFixed(0) : '--';
        const rain = h.precipitation !== undefined ? h.precipitation.toFixed(1) : '0';

        return `
            <div class="hourly-item">
                <div class="hourly-time">${timeStr}</div>
                <div class="hourly-icon">${icon}</div>
                <div class="hourly-temp">${temp}°</div>
                <div class="hourly-rain">💧 ${rain}mm</div>
            </div>
        `;
    }).join('');
}

// ============================================================
// DAILY FORECAST GRID
// ============================================================
function updateDailyForecast(dailyData) {
    if (!dailyData || dailyData.length === 0) return;

    const container = document.getElementById('dailyGrid');
    container.innerHTML = dailyData.map(d => {
        const date = new Date(d.time);
        const dayName = dayNames[date.getDay()];
        const dateStr = `${date.getDate()}/${date.getMonth() + 1}`;
        const icon = weatherIcons[d.weather_code] || '🌤️';
        const high = d.temperature_2m_max !== undefined ? d.temperature_2m_max.toFixed(0) : '--';
        const low = d.temperature_2m_min !== undefined ? d.temperature_2m_min.toFixed(0) : '--';
        const rain = d.precipitation_sum !== undefined ? d.precipitation_sum.toFixed(1) : '0';
        const wind = d.wind_speed_10m_max !== undefined ? d.wind_speed_10m_max.toFixed(0) : '--';

        return `
            <div class="daily-item">
                <div class="daily-day">${dayName}</div>
                <div class="daily-date">${dateStr}</div>
                <div class="daily-icon">${icon}</div>
                <div class="daily-temps">
                    <span class="daily-high">${high}°</span>
                    <span class="daily-low">${low}°</span>
                </div>
                <div class="daily-rain-info">🌧️ ${rain}mm</div>
                <div class="daily-wind-info">💨 ${wind}km/h</div>
            </div>
        `;
    }).join('');
}

// ============================================================
// LEAFLET MAP
// ============================================================
function initMap() {
    weatherMap = L.map('weatherMap', {
        zoomControl: true,
        scrollWheelZoom: true,
    }).setView([22.5, 78.5], 5);  // Center on India

    // Dark tile layer
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        attribution: '© OpenStreetMap © CARTO',
        maxZoom: 18,
    }).addTo(weatherMap);

    // Add Weather Radar Overlay (RainViewer)
    fetch('https://api.rainviewer.com/public/weather-maps.json')
        .then(res => res.json())
        .then(apiData => {
            if (apiData.radar && apiData.radar.past && apiData.radar.past.length > 0) {
                const latestFrame = apiData.radar.past[apiData.radar.past.length - 1];
                const ts = latestFrame.time;
                L.tileLayer(`https://tilecache.rainviewer.com/v2/radar/${ts}/256/{z}/{x}/{y}/2/1_1.png`, {
                    opacity: 0.6,
                    attribution: 'Radar data © RainViewer',
                    zIndex: 10
                }).addTo(weatherMap);
            }
        })
        .catch(err => console.log('Error loading radar data:', err));

    // Add markers for all cities
    const cities = {
        "Delhi": { lat: 28.6139, lon: 77.2090 },
        "Mumbai": { lat: 19.0760, lon: 72.8777 },
        "Bangalore": { lat: 12.9716, lon: 77.5946 },
        "Chennai": { lat: 13.0827, lon: 80.2707 },
        "Kolkata": { lat: 22.5726, lon: 88.3639 },
        "Hyderabad": { lat: 17.3850, lon: 78.4867 },
        "Ahmedabad": { lat: 23.0225, lon: 72.5714 },
        "Pune": { lat: 18.5204, lon: 73.8567 },
        "Jaipur": { lat: 26.9124, lon: 75.7873 },
        "Lucknow": { lat: 26.8467, lon: 80.9462 },
    };

    for (const [name, coords] of Object.entries(cities)) {
        const marker = L.circleMarker([coords.lat, coords.lon], {
            radius: 8,
            fillColor: '#3b82f6',
            color: '#ffffff',
            weight: 2,
            opacity: 0.9,
            fillOpacity: 0.8,
        }).addTo(weatherMap);

        marker.bindPopup(createPopupContent(name, null));
        marker.bindTooltip(name, {
            permanent: false,
            direction: 'top',
            className: 'city-tooltip',
        });

        marker.on('click', () => {
            document.getElementById('citySearchInput').value = name;
            currentCity = name;
            loadWeatherData();
        });

        mapMarkers[name] = marker;
    }

    // Map click event for "Any Location" feature
    weatherMap.on('click', function(e) {
        const lat = e.latlng.lat;
        const lon = e.latlng.lng;
        // Visual feedback
        L.popup()
            .setLatLng(e.latlng)
            .setContent("Fetching weather for this location...")
            .openOn(weatherMap);
        
        loadWeatherData(lat, lon);
    });
}

function createPopupContent(city, current) {
    if (!current) {
        return `<strong>${city}</strong><br>Click to view weather`;
    }
    const temp = current.temperature_2m !== undefined ? current.temperature_2m.toFixed(1) : '--';
    const desc = current.weather_description || '';
    const icon = weatherIcons[current.weather_code] || '🌤️';

    return `
        <div style="font-family:Inter;min-width:150px;">
            <strong style="font-size:14px;">${icon} ${city}</strong><br>
            <span style="font-size:12px;color:#aaa;">${desc}</span><br>
            <strong style="font-size:16px;">${temp}°C</strong>
        </div>
    `;
}

// ============================================================
// CHATBOT LOGIC
// ============================================================
document.getElementById('chatToggleBtn').addEventListener('click', () => {
    document.getElementById('chatWidget').classList.remove('hidden');
});

document.getElementById('sendChatBtn').addEventListener('click', sendChatMessage);
document.getElementById('chatInput').addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendChatMessage();
});

async function sendChatMessage() {
    const input = document.getElementById('chatInput');
    const msg = input.value.trim();
    if (!msg) return;

    appendMessage('user', msg);
    input.value = '';

    // We pass the current city context so the bot knows what to answer
    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: msg, city: currentCity })
        });
        const data = await response.json();
        appendMessage('bot', data.reply);
    } catch (err) {
        appendMessage('bot', "Sorry, I'm having trouble connecting to my neural network.");
    }
}

function appendMessage(sender, text) {
    const chatBody = document.getElementById('chatBody');
    const div = document.createElement('div');
    div.className = `chat-message ${sender}`;
    div.textContent = text;
    chatBody.appendChild(div);
    chatBody.scrollTop = chatBody.scrollHeight;
}

// ============================================================
// LOADING OVERLAY
// ============================================================
function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (show) {
        overlay.style.display = 'flex';
        overlay.style.opacity = '1';
    } else {
        overlay.style.opacity = '0';
        setTimeout(() => { overlay.style.display = 'none'; }, 500);
    }
}
