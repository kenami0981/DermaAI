import { useCallback, useEffect, useState } from "react";
import { Link, useParams, useNavigate } from "react-router-dom";
import api from "../services/api";
import { type SkinAnalysis, AnalysisStatus, Tag } from "../dto/analysis";
import { ProtectedImage } from "../components/ProtectedImage";
import "../styles/Details.css";
import * as signalR from "@microsoft/signalr";

const statusLabels: Record<AnalysisStatus, string> = {
    [AnalysisStatus.Pending]: "Oczekuje",
    [AnalysisStatus.Processing]: "W trakcie analizy",
    [AnalysisStatus.Completed]: "Zakończona",
    [AnalysisStatus.Failed]: "Błąd analizy",
};

const tagLabels: Record<Tag, string> = {
    [Tag.PoczatekCyklu]: "Początek cyklu",
    [Tag.SloneJedzenie]: "Słone jedzenie",
    [Tag.OstreJedzenie]: "Ostre jedzenie",
    [Tag.FastFood]: "Fast food",
    [Tag.Alkohol]: "Alkohol",
};

export const AnalysisDetails = () => {
    const { id } = useParams<{ id: string }>();
    const [analysis, setAnalysis] = useState<SkinAnalysis | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const navigate = useNavigate();

    const deleteAnalysis = async () => {
        if (!window.confirm("Czy na pewno chcesz usunąć analizę?")) return;

        try {
            await api.delete(`/SkinAnalysis/${id}`);
            navigate("/analysis");
        } catch (err: any) {
            setError(
                err.response?.status === 404
                    ? "Nie znaleziono analizy."
                    : "Nie udało się usunąć analizy."
            );
        }
    };
    const load = useCallback(async () => {
        try {
            const response = await api.get<SkinAnalysis>(`/SkinAnalysis/${id}`);
            setAnalysis(response.data);
            setError(null);
        } catch (err: any) {
            setError(
                err.response?.status === 404
                    ? "Nie znaleziono analizy."
                    : "Nie udało się pobrać analizy."
            );
        } finally {
            setLoading(false);
        }
    }, [id]);

    useEffect(() => {
        load();
    }, [load]);

    //SignalR
    useEffect(() => {
    const conn = new signalR.HubConnectionBuilder()
        .withUrl("https://localhost:7173/hubs/analysis", {
            accessTokenFactory: () => localStorage.getItem("token") ?? "",
        })
        .withAutomaticReconnect()
        .build();

    conn.on("AnalysisUpdated", (u: { analysisId: string; status: number }) => {
        if (u.analysisId === id) load();
    });

    conn.start().catch((err) => console.error("SignalR:", err));

    return () => {
        conn.off("AnalysisUpdated");
        conn.stop();
    };
}, [id, load]);
    const inProgress =
        analysis?.status === AnalysisStatus.Pending ||
        analysis?.status === AnalysisStatus.Processing;

    

    if (loading) return <p className="details-message">Ładowanie...</p>;

    if (error || !analysis) {
        return (
            <div className="details-page">
                <Link to="/analysis" className="details-back">← Wróć do listy</Link>
                <p className="login-error">{error ?? "Brak danych."}</p>
            </div>
        );
    }

    const result = analysis.status === AnalysisStatus.Completed ? analysis.result : null;

    return (
        <div className="details-page">
            <Link to="/analysis" className="details-back">← Wróć do listy</Link>

            <div className="details-header">
                <h1>Analiza z {new Date(analysis.uploadDate).toLocaleDateString("pl-PL")}</h1>
                <span className="details-badge">{statusLabels[analysis.status]}</span>
            </div>

            {inProgress && (
                <p className="details-muted">
                    Trwa analiza zdjęcia, strona odświeży się automatycznie...
                </p>
            )}
            {analysis.status === AnalysisStatus.Failed && (
                <p className="login-error">
                    Analiza nie powiodła się. Spróbuj dodać zdjęcie ponownie.
                </p>
            )}

            <div className="details-images">
                <div className="details-card">
                    <h3>Twoje zdjęcie</h3>
                    <ProtectedImage
                        url={`/SkinAnalysis/${analysis.id}/image`}
                        alt="Twoje zdjęcie"
                    />
                </div>

                <div className="details-card">
                    <h3>Wynik analizy AI</h3>
                    <ProtectedImage
                        url={
                            result?.outputImageUrl
                                ? `/SkinAnalysis/${analysis.id}/output-image`
                                : null
                        }
                        alt="Zdjęcie z wynikiem analizy"
                        emptyText="Zdjęcie z zaznaczonymi zmianami pojawi się po zakończeniu analizy."
                    />
                </div>
            </div>
            <div className="details-card">
            <h3>Legenda</h3>
            <p className="details-muted" style={{ marginBottom: 12 }}>
                Kolor ramki i numer obok niej oznaczają rodzaj wykrytej zmiany.
            </p>

            <ul className="legend-list">
                <li>
                    <span className="legend-swatch" style={{ borderColor: "#1EBE1E" }}>0</span>
                    <span><strong>Trądzik (ogólny)</strong> <span className="details-muted">(acne)</span></span>
                </li>

                <li>
                    <span className="legend-swatch" style={{ borderColor: "#00BEFF" }}>1</span>
                    <span><strong>Zaskórnik zamknięty</strong> <span className="details-muted">(closed_comedo)</span></span>
                </li>

                <li>
                    
                    <span className="legend-swatch" style={{ borderColor: "#DC0000" }}>2</span>
                    <span><strong>Guzek</strong> <span className="details-muted">(nodule)</span></span>
                </li>

                <li>
            
                    <span className="legend-swatch" style={{ borderColor: "#006EF0" }}>3</span>
                    <span><strong>Zaskórnik otwarty</strong> <span className="details-muted">(open_comedo)</span></span>
                </li>

                <li>
                    <span className="legend-swatch" style={{ borderColor: "#AF4BD7" }}>4</span>
                    <span><strong>Grudka</strong> <span className="details-muted">(papule)</span></span>
                </li>

                <li>
                   
                    <span className="legend-swatch" style={{ borderColor: "#D2D200" }}>5</span>
                    <span><strong>Krosta</strong> <span className="details-muted">(pustule)</span></span>
                </li>
            </ul>
        </div>

            {result && (
                <div className="details-stats">
                    <div className="details-stat">
                        <span>Wykryte zmiany</span>
                        <strong>{result.acneCount}</strong>
                    </div>
                    <div className="details-stat">
                        <span>Wskaźnik nasilenia</span>
                        <strong>{result.acneScore.toFixed(2)}</strong>
                    </div>
                    <div className="details-stat">
                        <span>TTA</span>
                        <strong>{result.tta_applied ? "tak" : "nie"}</strong>
                    </div>
                    <div className="details-stat">
                        <span>SAHI</span>
                        <strong>{result.sahi_applied ? "tak" : "nie"}</strong>
                    </div>
                </div>
            )}

            <div className="details-card">
                <h3>Notatki</h3>
                <p className={analysis.notes ? "" : "details-muted"}>
                    {analysis.notes || "Brak notatek."}
                </p>
            </div>

            <div className="details-card">
                <h3>Tagi</h3>
                {analysis.tags.length === 0 ? (
                    <p className="details-muted">Nie zaznaczono żadnych tagów.</p>
                ) : (
                    <div className="details-tags">
                        {analysis.tags.map((t) => (
                            <span key={t.id} className="details-tag">
                                {tagLabels[t.tag]}
                            </span>
                        ))}
                    </div>
                )}
            </div>
            <button className="details-delete-button"
                onClick={deleteAnalysis}>
                Usuń analizę
            </button>
        </div>
    );
};