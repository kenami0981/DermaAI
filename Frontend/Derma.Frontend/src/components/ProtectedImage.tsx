import { useEffect, useState } from "react";
import api from "../services/api";

interface Props {
    url: string | null;
    alt: string;
    emptyText?: string;
}

export const ProtectedImage = ({ url, alt, emptyText = "Brak zdjęcia." }: Props) => {
    const [src, setSrc] = useState<string | null>(null);
    const [failed, setFailed] = useState(false);

    useEffect(() => {
        if (!url) return;
        let objectUrl: string | null = null;
        let cancelled = false;
        setSrc(null);
        setFailed(false);

        api.get(url, { responseType: "blob" })
            .then((response) => {
                if (cancelled) return;
                objectUrl = URL.createObjectURL(response.data);
                setSrc(objectUrl);
            })
            .catch(() => {
                if (!cancelled) setFailed(true);
            });

        return () => {
            cancelled = true;
            if (objectUrl) URL.revokeObjectURL(objectUrl);
        };
    }, [url]);

    if (!url) return <p style={{ color: "#888" }}>{emptyText}</p>;
    if (failed) return <p className="login-error">Nie udało się załadować zdjęcia.</p>;
    if (!src) return <p style={{ color: "#888" }}>Ładowanie zdjęcia...</p>;

    return <img src={src} alt={alt} style={{ width: "100%", borderRadius: 8, display: "block" }} />;
};