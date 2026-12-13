import { Link } from "react-router-dom";
import { useAuth } from "../components/AuthContext";
import "../styles/MainPage.css";

const steps = [
    {
        title: "Dodaj zdjęcie",
        text: "Wgrywasz zdjęcie twarzy, datę jego wykonania, notatkę i opcjonalnie tagi (np. alkohol, fast food, początek cyklu).",
    },
    {
        title: "Model analizuje skórę",
        text: "Sieć neuronowa wykrywa na zdjęciu zmiany trądzikowe i zaznacza każdą z nich ramką.",
    },
    {
        title: "Dostajesz wynik",
        text: "Aplikacja podaje liczbę wykrytych zmian i wskaźnik nasilenia, a wynik zapisuje w historii.",
    },
    {
        title: "Obserwujesz zmiany w czasie",
        text: "Model porównuje analizy i sprawdza, co mogło wpłynąć na stan Twojej skóry. Końcowo dostaniesz wykresy progresu oraz rekomenacje od modelu.",
    },
];

const modelFacts = [
    { label: "Typ modelu", value: "Detekcja obiektów (YOLO)" },
    { label: "Rozdzielczość analizy", value: "1280 × 1280 px" },
    { label: "Wykrywana klasa", value: "zmiana trądzikowa" },
    { label: "Wynik", value: "ramki + pewność predykcji" },
];





export const MainPage = () => {
    const { isLoggedIn } = useAuth();

    return (
        <div className="main-page">
            <section className="hero">
                <h1>DermaAI</h1>
                <p className="hero-subtitle">
                    Aplikacja do analizy zmian trądzikowych na zdjęciach twarzy
                    i obserwacji stanu skóry w czasie.
                </p>
                <Link
                    to={isLoggedIn ? "/create-analysis" : "/login"}
                    className="hero-button"
                >
                    {isLoggedIn ? "Dodaj analizę" : "Zaloguj się i rozpocznij"}
                </Link>
                <span className="scroll-hint">↓ Przewiń, aby dowiedzieć się więcej</span>
            </section>

            <section className="section">
                <h2>Do czego służy aplikacja?</h2>
                <p className="section-lead">
                    DermaAI pomaga osobom z trądzikiem śledzić stan skóry w sposób
                    obiektywny. Aplikacja liczy zmiany na skórze
                    automatycznie na każdym zdjęciu. Dzięki temu widzisz, czy
                    pielęgnacja działa, a do analiz możesz dopisać czynniki stylu
                    życia, które mogą mieć na skórę wpływ. Dodatkowo otrzymasz rekomenacje co do kosmetyków lub zmiany nawyków żywieniowych.
                </p>
            </section>

            <section className="section">
                <h2>Jak to działa?</h2>
                <div className="steps">
                    {steps.map((s, i) => (
                        <div key={s.title} className="info-card">
                            <span className="step-number">{i + 1}</span>
                            <h3>{s.title}</h3>
                            <p>{s.text}</p>
                        </div>
                    ))}
                </div>
            </section>

            <section className="section">
                <h2>Model sztucznej inteligencji</h2>

                <div className="facts">
                    {modelFacts.map((f) => (
                        <div key={f.label} className="fact">
                            <span className="fact-label">{f.label}</span>
                            <strong>{f.value}</strong>
                        </div>
                    ))}
                </div>

                <div className="custom-block">
                    <h3>O modelu</h3>
                    <p>TODO</p>
                </div>

                <div className="custom-block">
                    <h3>Jak przebiega detekcja?</h3>
                    <p>TODO</p>
                </div>

                <div className="custom-block">
                    <h3>Poprawność modelu</h3>
                    <p>TODO</p>
                </div>

                <div className="custom-block">
                    <h3>Skąd pochodzą dane do nauki?</h3>
                    <p>TODO</p>
                </div>
            </section>

            <section className="section">
                <h2>Prywatność</h2>
                <p className="section-lead">
                    Zdjęcia twarzy to dane wrażliwe. Dostęp do analiz chroni
                    logowanie, a każdy użytkownik widzi wyłącznie własne zdjęcia,
                    wyniki i kosmetyki.
                </p>
            </section>

            <section className="section disclaimer">
                <strong>Ważne:</strong> DermaAI to aplikacja, która ma na celu pomoc w poprawie stanu skóry, jenakże aplikacja nie zastąpi profesjonalnej konsultacji z dermatologiem.
            </section>
        </div>
    );
};