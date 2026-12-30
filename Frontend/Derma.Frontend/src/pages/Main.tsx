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
                    <h3>Model YOLO v3.2 - detekcja trądziku</h3>
                    <p>Model odpowiada za lokalizację zmian trądzikowych w ramach jednej wspólnej klasy trądzikowej (acne), został wytrenowany na zbiorze ACNE04 z wykorzystaniem architektury YOLO26s.</p>
                </div>

                <div className="custom-block">
                    <h3>Model YOLO v4.1 - klasyfikacja trądziku</h3>
                    <p>Model powstał w ramach uczenia transferowego na bazie wag wersji v3.2 i rozróżnia pięć typów zmian trądzikowych - zaskórniki otwarte i zamknięte, grudki, krosty, guzki a także ogólną klasę zmian nietrądzikowych (wykwity łatwe do pomylenia z trądzikiem).</p>
                </div>

                <div className="custom-block">
                    <h3>Scalanie modeli v3.2 i v4.1</h3>
                    <p>Dla każdej detekcji modelu v3.2 wyszukiwana jest nakładająca się detekcja modelu v4.1. Jeśli model v4.1 rozpoznaje zmianę trądzikową z wysoką pewnością, całkowita pewność detekcji rośnie, a ramka otrzymuje wykryty typ zmiany. Jeśli rozpoznana zmiana to klasa nietrądzikowa, pewność spada o połowę. W efekcie v3.2 lokalizuje zmianę, a v4.1 klasyfikuje jej typ.</p>
                </div>

                <div className="custom-block">
                    <h3>Dane treningowe</h3>
                    <p>Modele wytrenowano na dwóch publicznych zbiorach: ACNE04 (1 204 zdjęcia, 32 443 zmiany - średnio 27 zmian na obraz) oraz ACNESCU (276 zdjęć, 31 502 zmiany - średnio 115 na obraz), co daje łącznie ponad 63 000 opisanych wykwitów. Zbiór ACNE04 rozpoznaje jedną ogólną klasę trądzikową, za to zbiór ACNESCU zawiera dziesięć szczegółowych kategorii zmian, m.in. zaskórniki (zamknięte i otwarte), grudki, krostki, guzki, blizny (zanikowe i przerostowe), melasmę, znamiona oraz inne zmiany.</p>
                </div>
                <div className="custom-block">
                    <h3>Głosowanie modeli</h3>
                    <p>Wyniki modeli YOLO oraz Faster R-CNN łączone są za pomocą mechanizmu głosowania - wartości pewności są normalizowane poprzez Z-score z funkcją sigmoidalną, a następnie detekcje łączone są na podstawie pokrycia ramek. Wykwity potwierdzone niezależnie przez oba modele otrzymują wyższą pewność końcową.</p>
                </div>
                
                <div className="custom-block">
                    <h3>Wskaźnik NASI</h3>
                    <p>NASI (Normalized Acne Severity Index) to automatycznie wyliczany wskaźnik nasilenia trądziku w skali od 0 do 1, w którym 50% wagi stanowi liczba zmian, 20% ich rozmiar, a 30% powierzchnia zajęcia twarzy, przy czym każda detekcja jest dodatkowo ważona swoją pewnością. </p>
                </div>
                <div className="custom-block">
                    <h3>Wyniki YOLO</h3>
                    <p>Wskaźnik mAP50 (w trybie wnioskowania TTA) wynosi 0,47 dla modelu v3.2 oraz 0,31 dla v4.1, co oznacza, że odpowiednio około 47% i 31% zmian zostaje poprawnie zlokalizowanych i sklasyfikowanych. Metryka ta jest wyznaczana jako pole pod krzywą precyzji i czułości w całym zakresie progu pewności, przy założeniu pokrycia ramki z rzeczywistą adnotacją na poziomie co najmniej 50%.</p>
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