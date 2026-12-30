using Derma.Domain;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Derma.Infrastructure
{
    public class Seed
    {
        public static async Task SeedData(DataContext context)
        {
            if (!context.CosmeticUsage.Any())
            {
                var userId = Guid.NewGuid();

                var cosmeticUsage = new List<CosmeticUsage>
        {
            new CosmeticUsage
            {
                Id = Guid.NewGuid(),
                UserId = userId,
                ProductName = "CeraVe Foaming Cleanser",
                Category = Category.Cleanser,
                StartDate = new DateTime(2025, 01, 10),
                EndDate = null,
                Frequency = "Twice daily",
                Notes = "No irritation, skin feels less oily"
            }
        };

                await context.CosmeticUsage.AddRangeAsync(cosmeticUsage);
            }

            if (!context.SkinAnalysis.Any())
            {
                var userId = Guid.NewGuid();

                var skinAnalysis = new List<SkinAnalysis>
        {
            new SkinAnalysis
            {
                Id = Guid.NewGuid(),
                UserId = userId,
                ImageUrl = "/images",
                Notes = "note",
                UploadDate = new DateTime(2025, 01, 10)
            }
        };

                await context.SkinAnalysis.AddRangeAsync(skinAnalysis);
            }

            await context.SaveChangesAsync();
        }
    }
}
