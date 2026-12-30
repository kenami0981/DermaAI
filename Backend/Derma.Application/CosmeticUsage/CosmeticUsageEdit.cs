using Derma.Infrastructure;
using MediatR;
using Microsoft.EntityFrameworkCore;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Derma.Application.CosmeticUsage
{
    public class CosmeticUsageEdit
    {
        public class Command : IRequest<bool>
        {
            public required Derma.Domain.CosmeticUsage CosmeticUsage { get; set; }
            public Guid UserId { get; set; }
            public bool IsAdmin { get; set; }
        }
        public class Handler : IRequestHandler<Command, bool> {
            private readonly DataContext _context;
            public Handler(DataContext context)
            {
                _context = context;
            }
            public async Task<bool> Handle(Command request, CancellationToken cancellationToken)
            {
                var query = _context.CosmeticUsage.Where(c => c.Id == request.CosmeticUsage.Id);

                if (!request.IsAdmin)
                    query = query.Where(c => c.UserId == request.UserId);

                var cosmeticUsage = await query.FirstOrDefaultAsync(cancellationToken);
                if (cosmeticUsage == null) return false;

                cosmeticUsage.ProductName = request.CosmeticUsage.ProductName;
                cosmeticUsage.Category = request.CosmeticUsage.Category;
                cosmeticUsage.StartDate = request.CosmeticUsage.StartDate;
                cosmeticUsage.EndDate = request.CosmeticUsage.EndDate;
                cosmeticUsage.Frequency = request.CosmeticUsage.Frequency;
                cosmeticUsage.Notes = request.CosmeticUsage.Notes;
               

                await _context.SaveChangesAsync(cancellationToken);
                return true;
            }
        }   
    }
}
