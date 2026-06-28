/**
 * House Price Prediction — Frontend Client
 *
 * Collects form inputs, converts to the full feature set expected by the API,
 * sends a POST request, and displays the result.
 */
const API_BASE = "http://127.0.0.1:8000";

/**
 * Collect all form field values into a dict matching the API schema.
 * Uses the same default values as the Pydantic schema for any fields
 * not present in the UI.
 */
function collectFormData() {
    const getVal = (id) => {
        const el = document.getElementById(id);
        if (!el) return undefined;
        if (el.type === "number" || el.tagName === "INPUT" && el.type === "number") {
            return el.value === "" ? undefined : Number(el.value);
        }
        return el.value;
    };

    return {
        // Required
        LotArea: getVal("LotArea") || 8450,
        OverallQual: getVal("OverallQual") || 7,
        YearBuilt: getVal("YearBuilt") || 2003,
        GrLivArea: getVal("GrLivArea") || 1710,

        // Size
        "1stFlrSF": getVal("1stFlrSF") || 856,
        "2ndFlrSF": getVal("2ndFlrSF") || 854,
        TotalBsmtSF: getVal("TotalBsmtSF") || 856,
        GarageArea: getVal("GarageArea") || 548,
        WoodDeckSF: getVal("WoodDeckSF") || 210,

        // Rooms
        FullBath: getVal("FullBath") || 2,
        HalfBath: getVal("HalfBath") || 1,
        BedroomAbvGr: getVal("BedroomAbvGr") || 3,
        TotRmsAbvGrd: getVal("TotRmsAbvGrd") || 8,
        KitchenAbvGr: getVal("KitchenAbvGr") || 1,
        Fireplaces: getVal("Fireplaces") || 1,
        GarageCars: getVal("GarageCars") || 2,

        // Quality
        KitchenQual: getVal("KitchenQual") || "TA",
        ExterQual: getVal("ExterQual") || "TA",
        BsmtQual: getVal("BsmtQual") || "TA",
        HeatingQC: getVal("HeatingQC") || "TA",
        GarageQual: getVal("GarageQual") || "TA",
        GarageFinish: getVal("GarageFinish") || "RFn",
        CentralAir: getVal("CentralAir") || "Y",

        // Defaults for fields not in the form
        MSZoning: "RL",
        Street: "Pave",
        Alley: "NA",
        LotShape: "Reg",
        LandContour: "Lvl",
        Utilities: "AllPub",
        LotConfig: "Inside",
        LandSlope: "Gtl",
        Neighborhood: "NAmes",
        Condition1: "Norm",
        Condition2: "Norm",
        BldgType: "1Fam",
        HouseStyle: "1Story",
        OverallCond: 5,
        RoofStyle: "Gable",
        RoofMatl: "CompShg",
        Exterior1st: "VinylSd",
        Exterior2nd: "VinylSd",
        MasVnrType: "None",
        MasVnrArea: 0,
        ExterCond: "TA",
        Foundation: "PConc",
        BsmtCond: "NA",
        BsmtExposure: "NA",
        BsmtFinType1: "NA",
        BsmtFinSF1: 0,
        BsmtFinType2: "NA",
        BsmtFinSF2: 0,
        BsmtUnfSF: 0,
        Heating: "GasA",
        Electrical: "SBrkr",
        LowQualFinSF: 0,
        BsmtFullBath: 0,
        BsmtHalfBath: 0,
        Functional: "Typ",
        FireplaceQu: "NA",
        GarageType: "NA",
        GarageYrBlt: null,
        GarageCond: "NA",
        PavedDrive: "Y",
        OpenPorchSF: 0,
        EnclosedPorch: 0,
        "3SsnPorch": 0,
        ScreenPorch: 0,
        PoolArea: 0,
        PoolQC: "NA",
        Fence: "NA",
        MiscFeature: "NA",
        MiscVal: 0,
        MoSold: 6,
        YrSold: 2010,
        SaleType: "WD",
        SaleCondition: "Normal",
    };
}

/**
 * Show/hide UI elements.
 */
function showLoading() {
    document.getElementById("loading").classList.remove("hidden");
    document.getElementById("result").classList.add("hidden");
}

function hideLoading() {
    document.getElementById("loading").classList.add("hidden");
}

function showResult(price) {
    const resultPanel = document.getElementById("result");
    const resultAmount = document.getElementById("result-amount");
    const resultError = document.getElementById("result-error");
    const resultStatus = document.getElementById("result-status");

    resultAmount.textContent = `$${price.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    resultStatus.textContent = "✓ Prediction successful";
    resultError.classList.add("hidden");
    resultPanel.classList.remove("hidden");
}

function showError(message) {
    const resultPanel = document.getElementById("result");
    const resultAmount = document.getElementById("result-amount");
    const resultError = document.getElementById("result-error");
    const resultStatus = document.getElementById("result-status");

    resultAmount.textContent = "$—";
    resultStatus.textContent = "✗ Prediction failed";
    resultError.textContent = message;
    resultError.classList.remove("hidden");
    resultPanel.classList.remove("hidden");
}

/**
 * Main prediction function — called by the Predict button.
 */
async function predictPrice() {
    const data = collectFormData();

    showLoading();

    try {
        const response = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
        });

        hideLoading();

        if (!response.ok) {
            const errorBody = await response.json().catch(() => ({}));
            const detail = errorBody.detail || `HTTP ${response.status}: Server error`;
            showError(detail);
            return;
        }

        const result = await response.json();
        showResult(result.predicted_price);
    } catch (err) {
        hideLoading();
        showError(`Could not reach API. Is the server running at ${API_BASE}?\n${err.message}`);
    }
}

/**
 * Reset form to default values.
 */
function resetForm() {
    document.getElementById("prediction-form").reset();
    document.getElementById("result").classList.add("hidden");
    document.getElementById("result-error").classList.add("hidden");
}

// Allow pressing Enter to submit
document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("prediction-form").addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            predictPrice();
        }
    });
});
