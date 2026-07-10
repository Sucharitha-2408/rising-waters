document.addEventListener('DOMContentLoaded', function() {
    
    // Auto-calculate Annual Rainfall from Monthly Rainfalls
    const monthlyInputs = document.querySelectorAll('.monthly-rain');
    const annualInput = document.getElementById('Annual_Rainfall');
    
    if (monthlyInputs.length > 0 && annualInput) {
        monthlyInputs.forEach(input => {
            input.addEventListener('input', calculateAnnualRainfall);
        });
    }
    
    function calculateAnnualRainfall() {
        let total = 0;
        monthlyInputs.forEach(input => {
            const val = parseFloat(input.value);
            if (!isNaN(val)) {
                total += val;
            }
        });
        annualInput.value = total.toFixed(2);
    }
    
    // Regional Presets Auto-fill
    const presetCards = document.querySelectorAll('.preset-card');
    if (presetCards.length > 0) {
        presetCards.forEach(card => {
            card.addEventListener('click', function() {
                // Remove active class from all
                presetCards.forEach(c => c.classList.remove('active'));
                // Add to current
                this.classList.add('active');
                
                // Get values
                const values = JSON.parse(this.dataset.values);
                
                // Auto-fill months
                for (const [month, val] of Object.entries(values)) {
                    const input = document.getElementById(month);
                    if (input) {
                        input.value = val;
                    }
                }
                
                // Calculate Annual
                calculateAnnualRainfall();
                
                // Set Cloud, Temp, Humidity values from preset
                if (this.dataset.cloud) document.getElementById('Cloud_Visibility').value = this.dataset.cloud;
                if (this.dataset.temp) document.getElementById('Temperature').value = this.dataset.temp;
                if (this.dataset.humidity) document.getElementById('Humidity').value = this.dataset.humidity;
            });
        });
    }
    
    // AJAX Prediction Submission
    const predictForm = document.getElementById('predict-form');
    if (predictForm) {
        predictForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            // Basic validation
            let isValid = true;
            const inputs = predictForm.querySelectorAll('input');
            inputs.forEach(input => {
                if (input.value === "") {
                    input.classList.add('is-invalid');
                    isValid = false;
                } else {
                    input.classList.remove('is-invalid');
                }
            });
            
            if (!isValid) return;
            
            // Show Loading Spinner
            const overlay = document.getElementById('loading-overlay');
            if (overlay) overlay.classList.add('active');
            
            // Prepare Form Data
            const formData = new FormData(predictForm);
            const data = {};
            formData.forEach((value, key) => {
                data[key] = parseFloat(value);
            });
            
            // Send request (Wait at least 1 second to showcase the loader animation smoothly)
            setTimeout(() => {
                fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(data)
                })
                .then(response => response.json())
                .then(res => {
                    // Hide Loader
                    if (overlay) overlay.classList.remove('active');
                    
                    if (res.error) {
                        alert("Error: " + res.error);
                        return;
                    }
                    
                    // Show Result Box
                    const resultContainer = document.getElementById('result-container');
                    const resultCard = document.getElementById('result-card');
                    const floodText = document.getElementById('result-flood');
                    const probText = document.getElementById('result-probability');
                    const riskText = document.getElementById('result-risk');
                    const probBar = document.getElementById('result-prob-bar');
                    const recommendations = document.getElementById('result-recommendation');
                    
                    // Reset Classes
                    resultCard.className = 'glass-card animate-fade-in ';
                    
                    // Set probability bar width and color
                    const prob = res.probability * 100;
                    probText.innerText = prob.toFixed(1) + '%';
                    probBar.style.width = prob + '%';
                    
                    if (res.risk_level === 'Safe') {
                        resultCard.classList.add('result-card-safe');
                        floodText.innerHTML = '<span class="text-success"><i class="fas fa-check-circle"></i> Flood Not Likely</span>';
                        riskText.className = 'badge bg-success';
                        riskText.innerText = 'Safe / Low Risk';
                        recommendations.innerHTML = '<li>Weather conditions are stable. No immediate precautions needed.</li><li>Continue monitoring regional forecasts.</li>';
                    } else if (res.risk_level === 'Moderate') {
                        resultCard.classList.add('result-card-moderate');
                        floodText.innerHTML = '<span class="text-warning"><i class="fas fa-exclamation-triangle"></i> Flood Possible</span>';
                        riskText.className = 'badge bg-warning text-dark';
                        riskText.innerText = 'Moderate Risk';
                        recommendations.innerHTML = '<li>Slight risk of flooding. Stay alert for official weather updates.</li><li>Ensure drainage systems around your property are clear.</li><li>Prepare a basic emergency kit.</li>';
                    } else {
                        resultCard.classList.add('result-card-danger');
                        floodText.innerHTML = '<span class="text-danger"><i class="fas fa-radiation"></i> Flood Highly Likely</span>';
                        riskText.className = 'badge bg-danger';
                        riskText.innerText = 'High Risk / Warning';
                        recommendations.innerHTML = '<li><strong>Take immediate safety precautions!</strong> flooding is highly probable.</li><li>Move valuable items and electronics to higher levels.</li><li>Prepare to evacuate if local authorities issue an order.</li><li>Avoid traveling through flooded streets.</li>';
                    }
                    
                    // Smooth Scroll to Result
                    resultContainer.style.display = 'block';
                    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
                })
                .catch(err => {
                    if (overlay) overlay.classList.remove('active');
                    console.error(err);
                    alert("Prediction service error occurred.");
                });
            }, 1200);
        });
    }
});
