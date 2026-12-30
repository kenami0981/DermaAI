using FluentValidation;

namespace Derma.Application.CosmeticUsage
{
    public class CosmeticUsageValidator : AbstractValidator<Derma.Domain.CosmeticUsage>
    {
        private static readonly string[] AllowedFrequencies =
        {
            "Daily", "TwiceDaily", "EveryOtherDay", "EveryThreeDays",
            "Weekly", "Biweekly", "Monthly", "AsNeeded"
        };
        public CosmeticUsageValidator()
        {
            RuleFor(x => x.ProductName)
                .NotEmpty().WithMessage("Nazwa produktu jest wymagana.")
                .MaximumLength(200).WithMessage("Nazwa produktu może mieć maksymalnie 200 znaków.");

            RuleFor(x => x.Category)
                .IsInEnum().WithMessage("Nieprawidłowa kategoria.");

            RuleFor(x => x.StartDate)
                .NotEmpty().WithMessage("Data rozpoczęcia jest wymagana.")
                .Must(d => d <= DateTime.UtcNow.AddDays(1))
                .WithMessage("Data rozpoczęcia nie może być z przyszłości.");

            RuleFor(x => x.EndDate)
                .Must((x, end) => end == null || end >= x.StartDate)
                .WithMessage("Data zakończenia nie może być wcześniejsza niż data rozpoczęcia.");

            RuleFor(x => x.Frequency)
                .Must(f => f == null || AllowedFrequencies.Contains(f))
                .WithMessage("Nieprawidłowa częstotliwość.");

            RuleFor(x => x.Notes)
                .MaximumLength(1000).WithMessage("Notatka może mieć maksymalnie 1000 znaków.");
        }
    }
}