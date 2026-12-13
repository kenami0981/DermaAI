import { useState, type FormEvent, type ChangeEvent } from "react";
import { useNavigate } from "react-router-dom";
import api from "../services/api";
import { Tag } from "../dto/analysis";

const tagLabels: Record<Tag, string> = {
    [Tag.PoczatekCyklu]: "Początek cyklu",
    [Tag.SloneJedzenie]: "Słone jedzenie",
    [Tag.OstreJedzenie]: "Ostre jedzenie",
    [Tag.FastFood]: "Fast food",
    [Tag.Alkohol]: "Alkohol",
};

const allTags = Object.values(Tag).filter((v): v is Tag => typeof v === "number");

const today = () => new Date().toISOString().slice(0, 10);

export const AnalysisCreate = () => {
    const navigate = useNavigate();

    const [file, setFile] = useState<File | null>(null);
    const [preview, setPreview] = useState<string | null>(null);
    const [date, setDate] = useState(today());
    const [notes, setNotes] = useState("");
    const [selectedTags, setSelectedTags] = useState<Tag[]>([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const handleFile = (e: ChangeEvent<HTMLInputElement>) => {
        const f = e.target.files?.[0] ?? null;
        setError(null);

        if (preview) URL.revokeObjectURL(preview);

        if (f && !["image/jpeg", "image/png"].includes(f.type)) {
            setError("Dozwolone formaty: jpg, jpeg, png.");
            setFile(null);
            setPreview(null);
            return;
        }
        if (f && f.size > 10_000_000) {
            setError("Plik może mieć maksymalnie 10 MB.");
            setFile(null);
            setPreview(null);
            return;
        }

        setFile(f);
        setPreview(f ? URL.createObjectURL(f) : null);
    };

    const toggleTag = (tag: Tag) => {
        setSelectedTags((prev) =>
            prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]
        );
    };

    const handleSubmit = async (e: FormEvent) => {
        e.preventDefault();
        setError(null);

        if (!file) {
            setError("Wybierz zdjęcie.");
            return;
        }

        const formData = new FormData();
        formData.append("Image", file);
        formData.append("notes", notes);
        formData.append("uploadDate", new Date(date).toISOString());
        selectedTags.forEach((t) => formData.append("tags", String(t)));

        setLoading(true);
        try {
            await api.post("/SkinAnalysis", formData);
            navigate("/analysis");
        } catch (err: any) {
            const data = err.response?.data;
            if (Array.isArray(data)) {
                setError(data.map((x: any) => x.errorMessage).join(" "));
            } else if (typeof data === "string") {
                setError(data);
            } else {
                setError("Nie udało się dodać analizy.");
            }
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="login-container">
            <form className="login-card" onSubmit={handleSubmit}>
                <h1>Nowa analiza</h1>
                <p className="login-subtitle">Wyślij zdjęcie do analizy</p>

                <div className="form-group">
                    <label>Zdjęcie</label>
                    <input type="file" accept="image/png,image/jpeg" onChange={handleFile} />
                    {preview && (
                        <img
                            src={preview}
                            alt="Podgląd"
                            style={{ marginTop: 12, maxWidth: "100%", borderRadius: 8 }}
                        />
                    )}
                </div>

                <div className="form-group">
                    <label>Kiedy zostało zrobione zdjęcie?</label>
                    <input
                        type="date"
                        value={date}
                        max={today()}
                        onChange={(e) => setDate(e.target.value)}
                        required
                    />
                </div>

                <div className="form-group">
                    <label>Notatki</label>
                    <input
                        type="text"
                        value={notes}
                        maxLength={1000}
                        onChange={(e) => setNotes(e.target.value)}
                        placeholder="Opcjonalnie"
                    />
                </div>

                <div className="form-group">
                    <label>Co robiłaś? (opcjonalnie)</label>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                        {allTags.map((tag) => (
                            <label
                                key={tag}
                                style={{
                                    display: "flex",
                                    alignItems: "center",
                                    gap: 6,
                                    padding: "6px 12px",
                                    border: `1px solid ${selectedTags.includes(tag) ? "#368b78" : "#ddd"}`,
                                    background: selectedTags.includes(tag) ? "#e6f2ef" : "white",
                                    borderRadius: 8,
                                    cursor: "pointer",
                                    fontWeight: 400,
                                    marginBottom: 0,
                                }}
                            >
                                <input
                                    type="checkbox"
                                    checked={selectedTags.includes(tag)}
                                    onChange={() => toggleTag(tag)}
                                    style={{ width: "auto" }}
                                />
                                {tagLabels[tag]}
                            </label>
                        ))}
                    </div>
                </div>

                {error && <p className="login-error">{error}</p>}

                <button type="submit" className="submit-button" disabled={loading}>
                    {loading ? "Wysyłanie..." : "Dodaj analizę"}
                </button>
            </form>
        </div>
    );
}