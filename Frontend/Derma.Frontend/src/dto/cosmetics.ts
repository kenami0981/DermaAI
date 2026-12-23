export const Category = {
    Cleanser: 0,
    Toner: 1,
    Moisturizer: 2,
    Serum: 3,
    Sunscreen: 4,
    Treatment: 5,
    Other: 6,
} as const;
export type Category = (typeof Category)[keyof typeof Category];

export interface CosmeticUsage {
    id: string;
    userId: string;
    productName: string;
    category: Category;
    startDate: string;
    endDate: string | null;
    frequency: string | null;
    notes: string | null;
}
export const Frequency = {
    Daily: "Daily",
    TwiceDaily: "TwiceDaily",
    EveryOtherDay: "EveryOtherDay",
    EveryThreeDays: "EveryThreeDays",
    Weekly: "Weekly",
    Biweekly: "Biweekly",
    Monthly: "Monthly",
    AsNeeded: "AsNeeded",
} as const;
export type Frequency = (typeof Frequency)[keyof typeof Frequency];