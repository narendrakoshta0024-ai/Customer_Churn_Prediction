
// ==========================================
// 1. SMART PHONE SERVICE DROPDOWN
// ==========================================

const phoneService = document.getElementById("PhoneService");
const multipleLines = document.getElementById("MultipleLines");
 
function updatePhoneOptions() {

    if (!phoneService || !multipleLines) return;

    if (phoneService.value === "No") {

        multipleLines.innerHTML = `
            <option value="No phone service">
                No phone service
            </option>
        `;

    } else {

        multipleLines.innerHTML = `
            <option value="No">No</option>
            <option value="Yes">Yes</option>
        `;
    }
}


// ==========================================
// 2. SMART INTERNET SERVICE DROPDOWN
// ==========================================

const internetService = document.getElementById("InternetService");

const internetFields = document.querySelectorAll(
    ".internet-service"
);

function updateInternetOptions() {

    if (!internetService) return;

    internetFields.forEach(function(field) {

        if (internetService.value === "No") {

            field.innerHTML = `
                <option value="No internet service">
                    No internet service
                </option>
            `;

        } else {

            field.innerHTML = `
                <option value="Yes">Yes</option>
                <option value="No">No</option>
            `;
        }

    });
}


// ==========================================
// 3. EVENT LISTENERS
// ==========================================

if (phoneService) {

    phoneService.addEventListener(
        "change",
        updatePhoneOptions
    );

    updatePhoneOptions();
}

if (internetService) {

    internetService.addEventListener(
        "change",
        updateInternetOptions
    );

    updateInternetOptions();
}


// ==========================================
// 4. DASHBOARD CHARTS
// ==========================================

// Check whether dashboard data exists
const dashboardData = window.dashboardData;

if (dashboardData && typeof Chart !== "undefined") {

    // CHURN DOUGHNUT CHART

    const churnCanvas = document.getElementById("churnChart");

    if (churnCanvas) {

        new Chart(churnCanvas, {

            type: "doughnut",

            data: {

                labels: ["Churn", "No Churn"],

                datasets: [{

                    data: [
                        dashboardData.churn,
                        dashboardData.noChurn
                    ],

                    backgroundColor: [
                        "#ef4444",
                        "#16a34a"
                    ],

                    borderWidth: 0

                }]

            },

            options: {

                responsive: true,

                maintainAspectRatio: false,

                plugins: {

                    legend: {
                        position: "bottom"
                    }

                }

            }

        });

    }


    // RISK BAR CHART

    const riskCanvas = document.getElementById("riskChart");

    if (riskCanvas) {

        new Chart(riskCanvas, {

            type: "bar",

            data: {

                labels: ["Low", "Medium", "High"],

                datasets: [{

                    label: "Predictions",

                    data: [
                        dashboardData.lowRisk,
                        dashboardData.mediumRisk,
                        dashboardData.highRisk
                    ],

                    backgroundColor: [
                        "#16a34a",
                        "#eab308",
                        "#ef4444"
                    ],

                    borderRadius: 7

                }]

            },

            options: {

                responsive: true,

                maintainAspectRatio: false,

                scales: {

                    y: {
                        beginAtZero: true,
                        ticks: {
                            precision: 0
                        }
                    }

                },

                plugins: {

                    legend: {
                        display: false
                    }

                }

            }

        });

    }

}
