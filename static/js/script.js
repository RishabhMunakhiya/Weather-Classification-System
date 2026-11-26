/**
 * WeatherAI — Minimal Frontend Interactions
 * Handles mobile navigation, preset fills, validation, loading states, and probability bar animations.
 */

document.addEventListener("DOMContentLoaded", () => {
    // 1. Mobile Navigation Drawer
    const navToggle = document.getElementById("navToggle");
    const navMenu = document.getElementById("navMenu");

    if (navToggle && navMenu) {
        navToggle.addEventListener("click", () => {
            const isOpen = navMenu.classList.toggle("is-open");
            navToggle.setAttribute("aria-expanded", String(isOpen));
        });

        document.addEventListener("click", (event) => {
            if (!navToggle.contains(event.target) && !navMenu.contains(event.target)) {
                navMenu.classList.remove("is-open");
                navToggle.setAttribute("aria-expanded", "false");
            }
        });
    }

    // 2. Prediction Form: Presets, Validation, Reset & Loading Animation
    const predictForm = document.getElementById("predictForm");
    const predictBtn = document.getElementById("predictSubmitBtn");
    const resetBtn = document.getElementById("predictResetBtn");
    const clientAlert = document.getElementById("clientErrorBanner");

    if (predictForm) {
        const controls = Array.from(predictForm.querySelectorAll(".field-control"));

        const clearErrors = () => {
            controls.forEach((el) => el.classList.remove("input-error"));
            if (clientAlert) {
                clientAlert.hidden = true;
                clientAlert.textContent = "";
            }
        };

        controls.forEach((control) => {
            control.addEventListener("input", () => control.classList.remove("input-error"));
            control.addEventListener("change", () => control.classList.remove("input-error"));
        });

        // Quick sample presets from test split
        const presetButtons = document.querySelectorAll("[data-preset]");
        presetButtons.forEach((btn) => {
            btn.addEventListener("click", () => {
                try {
                    const data = JSON.parse(btn.getAttribute("data-preset"));
                    clearErrors();
                    Object.entries(data).forEach(([fieldId, value]) => {
                        const input = document.getElementById(fieldId);
                        if (input) {
                            input.value = String(value);
                        }
                    });
                } catch (err) {
                    console.error("Failed to parse preset payload:", err);
                }
            });
        });

        if (resetBtn) {
            resetBtn.addEventListener("click", () => {
                clearErrors();
                controls.forEach((el) => {
                    el.value = "";
                });
                if (predictBtn) {
                    predictBtn.classList.remove("is-loading");
                    predictBtn.disabled = false;
                }
            });
        }

        predictForm.addEventListener("submit", (event) => {
            clearErrors();
            const invalidMessages = [];

            controls.forEach((el) => {
                const label = el.getAttribute("data-label") || el.name;
                const val = el.value.trim();

                if (val === "") {
                    el.classList.add("input-error");
                    invalidMessages.push(`${label} is required.`);
                    return;
                }

                if (el.tagName === "INPUT" && el.type === "number") {
                    const num = Number(val);
                    const min = el.min !== "" ? Number(el.min) : -Infinity;
                    const max = el.max !== "" ? Number(el.max) : Infinity;

                    if (Number.isNaN(num) || !Number.isFinite(num)) {
                        el.classList.add("input-error");
                        invalidMessages.push(`${label} must be a valid number.`);
                    } else if (num < min || num > max) {
                        el.classList.add("input-error");
                        invalidMessages.push(`${label} must be between ${min} and ${max}.`);
                    }
                }
            });

            if (invalidMessages.length > 0) {
                event.preventDefault();
                if (clientAlert) {
                    clientAlert.hidden = false;
                    clientAlert.innerHTML = `<strong>Check your inputs:</strong><ul>${invalidMessages
                        .map((msg) => `<li>${msg}</li>`)
                        .join("")}</ul>`;
                    clientAlert.scrollIntoView({ behavior: "smooth", block: "nearest" });
                }
                return;
            }

            if (predictBtn) {
                predictBtn.classList.add("is-loading");
                predictBtn.disabled = true;
                const labelEl = predictBtn.querySelector(".btn-text");
                if (labelEl) {
                    labelEl.textContent = "Classifying...";
                }
            }
        });
    }

    // 3. Result Page: Animate Probability Distribution Bars
    const probFills = document.querySelectorAll(".prob-fill[data-width]");
    if (probFills.length > 0) {
        requestAnimationFrame(() => {
            setTimeout(() => {
                probFills.forEach((bar) => {
                    bar.style.width = `${bar.getAttribute("data-width")}%`;
                });
            }, 80);
        });
    }
});
