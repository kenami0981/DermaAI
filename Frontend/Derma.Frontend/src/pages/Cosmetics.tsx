import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import api from "../services/api";
import { Category, Frequency, type CosmeticUsage } from "../dto/cosmetics";
import "../styles/Cosmetics.css";

const categoryLabels: Record<Category, string> = {
    [Category.Cleanser]: "Środek myjący",
    [Category.Toner]: "Tonik",
    [Category.Moisturizer]: "Krem nawilżający",
    [Category.Serum]: "Serum",
    [Category.Sunscreen]: "Filtr SPF",
    [Category.Treatment]: "Preparat leczniczy",
    [Category.Other]: "Inne",
};
const frequencyLabels: Record<Frequency, string> = {
    [Frequency.Daily]: "Codziennie",
    [Frequency.TwiceDaily]: "2 razy dziennie",
    [Frequency.EveryOtherDay]: "Co drugi dzień",
    [Frequency.EveryThreeDays]: "Co 3 dni",
    [Frequency.Weekly]: "Raz w tygodniu",
    [Frequency.Biweekly]: "Co 2 tygodnie",
    [Frequency.Monthly]: "Raz w miesiącu",
    [Frequency.AsNeeded]: "W razie potrzeby",
};
const allFrequencies = Object.values(Frequency) as Frequency[];
const allCategories = Object.values(Category) as Category[];

const palette = ["#368b78", "#e07a5f", "#3d85c6", "#b565a7", "#d4a017", "#6b8e23", "#c0504d", "#5b6abf"];
const weekdays = ["Pn", "Wt", "Śr", "Cz", "Pt", "So", "Nd"];
const monthNames = [
    "Styczeń", "Luty", "Marzec", "Kwiecień", "Maj", "Czerwiec",
    "Lipiec", "Sierpień", "Wrzesień", "Październik", "Listopad", "Grudzień",
];
const intervalDays: Partial<Record<Frequency, number>> = {
    [Frequency.Daily]: 1,
    [Frequency.TwiceDaily]: 1,
    [Frequency.EveryOtherDay]: 2,
    [Frequency.EveryThreeDays]: 3,
    [Frequency.Weekly]: 7,
    [Frequency.Biweekly]: 14,
};
const dayNumber = (key: string) => {
    const [y, m, d] = key.split("-").map(Number);
    return Math.round(Date.UTC(y, m - 1, d) / 86400000);
};
const frequencyText = (f: string | null) =>
    f && f in frequencyLabels ? frequencyLabels[f as Frequency] : f ?? "";

const toKey = (d: Date) =>
    `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

const dayOf = (s: string) => s.slice(0, 10);

const colorFor = (name: string) => {
    let hash = 0;
    for (const ch of name.toLowerCase()) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
    return palette[hash % palette.length];
};

const emptyForm = {
    productName: "",
    category: Category.Cleanser as Category,
    startDate: toKey(new Date()),
    endDate: "",
    frequency: Frequency.Daily as Frequency,
    notes: "",
};

export const Cosmetics = () => {
    const [items, setItems] = useState<CosmeticUsage[]>([]);
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState<string | null>(null);

    const today = new Date();
    const todayKey = toKey(today);
    const [month, setMonth] = useState(new Date(today.getFullYear(), today.getMonth(), 1));
    const [selectedDay, setSelectedDay] = useState<string>(todayKey);

    const [form, setForm] = useState(emptyForm);
    const [saving, setSaving] = useState(false);
    const [formError, setFormError] = useState<string | null>(null);

    const load = useCallback(async () => {
        try {
            const response = await api.get<CosmeticUsage[]>("/CosmeticUsage");
            setItems(response.data);
            setLoadError(null);
        } catch {
            setLoadError("Nie udało się pobrać kosmetyków.");
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => {
        load();
    }, [load]);

    const isActiveOn = (c: CosmeticUsage, key: string) => {
    const start = dayOf(c.startDate);
    const end = c.endDate ? dayOf(c.endDate) : todayKey;
    if (key < start || key > end) return false;

    const freq = c.frequency as Frequency | null;

    if (freq === Frequency.AsNeeded) return key === start;   // tylko dzień startu

    if (freq === Frequency.Monthly)
        return Number(key.slice(8)) === Number(start.slice(8));

    const interval = freq ? intervalDays[freq] : undefined;
    if (!interval) return true;   // brak częstotliwości lub stary wpis z wolnym tekstem: każdy dzień

    return (dayNumber(key) - dayNumber(start)) % interval === 0;
};

    const cells = useMemo(() => {
        const year = month.getFullYear();
        const m = month.getMonth();
        const offset = (new Date(year, m, 1).getDay() + 6) % 7; 
        const daysInMonth = new Date(year, m + 1, 0).getDate();
        const result: (string | null)[] = Array(offset).fill(null);
        for (let d = 1; d <= daysInMonth; d++) result.push(toKey(new Date(year, m, d)));
        return result;
    }, [month]);

    const activeOn = (key: string) => items.filter((c) => isActiveOn(c, key));
    const selectedItems = activeOn(selectedDay);

    const changeMonth = (delta: number) =>
        setMonth(new Date(month.getFullYear(), month.getMonth() + delta, 1));

    const setField = <K extends keyof typeof emptyForm>(key: K, value: (typeof emptyForm)[K]) =>
        setForm((f) => ({ ...f, [key]: value }));

    const handleSubmit = async (e: FormEvent) => {
        e.preventDefault();
        setFormError(null);

        if (form.endDate && form.endDate < form.startDate) {
            setFormError("Data zakończenia nie może być wcześniejsza niż data rozpoczęcia.");
            return;
        }

        setSaving(true);
        try {
            await api.post("/CosmeticUsage", {
                productName: form.productName.trim(),
                category: form.category,
                startDate: new Date(form.startDate).toISOString(),
                endDate: form.endDate ? new Date(form.endDate).toISOString() : null,
                frequency: form.frequency.trim() || null,
                notes: form.notes.trim() || null,
            });
            setForm({ ...emptyForm, startDate: toKey(new Date()) });
            await load();
        } catch (err: any) {
            const data = err.response?.data;
            if (Array.isArray(data)) {
                setFormError(data.map((x: any) => x.errorMessage).join(" "));
            } else {
                setFormError("Nie udało się dodać kosmetyku.");
            }
        } finally {
            setSaving(false);
        }
    };

    const handleDelete = async (id: string) => {
        if (!window.confirm("Usunąć ten kosmetyk?")) return;
        try {
            await api.delete(`/CosmeticUsage/${id}`);
            await load();
        } catch {
            setLoadError("Nie udało się usunąć kosmetyku.");
        }
    };

    return (
        <div className="cosmetics-page">
            <div className="cosmetics-calendar-col">
                <div className="cosmetics-card">
                    <div className="cal-header">
                        <button type="button" className="cal-nav" onClick={() => changeMonth(-1)}>‹</button>
                        <h2>{monthNames[month.getMonth()]} {month.getFullYear()}</h2>
                        <button type="button" className="cal-nav" onClick={() => changeMonth(1)}>›</button>
                    </div>

                    {loading && <p className="cosmetics-muted">Ładowanie...</p>}
                    {loadError && <p className="login-error">{loadError}</p>}

                    <div className="cal-grid">
                        {weekdays.map((w) => (
                            <div key={w} className="cal-weekday">{w}</div>
                        ))}

                        {cells.map((key, i) => {
                            if (!key) return <div key={`e${i}`} className="cal-cell empty" />;
                            const active = activeOn(key);
                            const classes = [
                                "cal-cell",
                                key === todayKey ? "today" : "",
                                key === selectedDay ? "selected" : "",
                            ].join(" ");
                            return (
                                <button
                                    type="button"
                                    key={key}
                                    className={classes}
                                    onClick={() => setSelectedDay(key)}
                                >
                                    <span className="cal-day-number">{Number(key.slice(8))}</span>
                                    <span className="cal-chips">
                                        {active.slice(0, 3).map((c) => (
                                            <span
                                                key={c.id}
                                                className="cal-chip"
                                                style={{ background: colorFor(c.productName) }}
                                                title={c.productName}
                                            >
                                                {c.productName}
                                            </span>
                                        ))}
                                        {active.length > 3 && (
                                            <span className="cal-more">+{active.length - 3}</span>
                                        )}
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                </div>

                <div className="cosmetics-card">
                    <h3>
                        {new Date(selectedDay).toLocaleDateString("pl-PL", {
                            day: "numeric", month: "long", year: "numeric",
                        })}
                    </h3>
                    {selectedItems.length === 0 ? (
                        <p className="cosmetics-muted">Tego dnia nie używano żadnych kosmetyków.</p>
                    ) : (
                        <ul className="day-list">
                            {selectedItems.map((c) => (
                                <li key={c.id}>
                                    <span className="dot" style={{ background: colorFor(c.productName) }} />
                                    <div>
                                        <strong>{c.productName}</strong>
                                        <span className="cosmetics-muted">
                                            {" "}· {categoryLabels[c.category]}
                                            {c.frequency ? ` · ${frequencyText(c.frequency)}` : ""}
                                        </span>
                                        {c.notes && <p className="cosmetics-muted">{c.notes}</p>}
                                    </div>
                                </li>
                            ))}
                        </ul>
                    )}
                </div>
            </div>

            <aside className="cosmetics-side-col">
                <form className="cosmetics-card" onSubmit={handleSubmit}>
                    <h3>Dodaj kosmetyk</h3>

                    <div className="form-group">
                        <label>Nazwa produktu</label>
                        <input
                            type="text"
                            value={form.productName}
                            maxLength={200}
                            onChange={(e) => setField("productName", e.target.value)}
                            placeholder="np. CeraVe Moisturizing Cream"
                            required
                        />
                    </div>

                    <div className="form-group">
                        <label>Kategoria</label>
                        <select
                            value={form.category}
                            onChange={(e) => setField("category", Number(e.target.value) as Category)}
                        >
                            {allCategories.map((c) => (
                                <option key={c} value={c}>{categoryLabels[c]}</option>
                            ))}
                        </select>
                    </div>

                    <div className="form-group">
                        <label>Data rozpoczęcia</label>
                        <input
                            type="date"
                            value={form.startDate}
                            onChange={(e) => setField("startDate", e.target.value)}
                            required
                        />
                    </div>

                    <div className="form-group">
                        <label>Data zakończenia (puste = nadal używam)</label>
                        <input
                            type="date"
                            value={form.endDate}
                            min={form.startDate}
                            onChange={(e) => setField("endDate", e.target.value)}
                        />
                    </div>

                    <div className="form-group">
                    <label>Częstotliwość</label>
                    <select value={form.frequency} onChange={(e) => setField("frequency", e.target.value as Frequency)}>
                        {allFrequencies.map((f) => (
                            <option key={f} value={f}>{frequencyLabels[f]}</option>))}
                    </select>
                </div>

                    <div className="form-group">
                        <label>Notatki</label>
                        <textarea
                            value={form.notes}
                            maxLength={1000}
                            rows={3}
                            onChange={(e) => setField("notes", e.target.value)}
                            placeholder="Opcjonalnie"
                        />
                    </div>

                    {formError && <p className="login-error">{formError}</p>}

                    <button type="submit" className="submit-button" disabled={saving}>
                        {saving ? "Zapisywanie..." : "Dodaj kosmetyk"}
                    </button>
                </form>

                <div className="cosmetics-card">
                    <h3>Twoje kosmetyki</h3>
                    {items.length === 0 ? (
                        <p className="cosmetics-muted">Nie dodano jeszcze żadnych kosmetyków.</p>
                    ) : (
                        <ul className="product-list">
                            {items.map((c) => (
                                <li key={c.id}>
                                    <span className="dot" style={{ background: colorFor(c.productName) }} />
                                    <div className="product-info">
                                        <strong>{c.productName}</strong>
                                        <span className="cosmetics-muted">
                                            {dayOf(c.startDate)} → {c.endDate ? dayOf(c.endDate) : "teraz"}
                                        </span>
                                    </div>
                                    <button
                                        type="button"
                                        className="delete-btn"
                                        onClick={() => handleDelete(c.id)}
                                        title="Usuń"
                                    >
                                        ✕
                                    </button>
                                </li>
                            ))}
                        </ul>
                    )}
                </div>
            </aside>
        </div>
    );
};