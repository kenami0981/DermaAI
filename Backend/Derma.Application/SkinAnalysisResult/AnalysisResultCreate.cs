using Derma.Infrastructure;
using MediatR;
using Microsoft.AspNetCore.SignalR;
using Derma.Application.Core;

namespace Derma.Application.AnalysisResult
{

    public class AnalysisResultCreate
    {

        public class Command : IRequest<Unit>
        {
            public required Derma.Domain.AnalysisResult AnalysisResult { get; set; }
        }

        public class Handler : IRequestHandler<Command, Unit>
        {
            

            
            private readonly DataContext _context;
            private readonly IHubContext<AnalysisHub> _hub;
            public Handler(DataContext context, IHubContext<AnalysisHub> hub)
            {
                _context = context;
                _hub = hub;
            }

            public async Task<Unit> Handle(Command request, CancellationToken cancellationToken)
            {
                var result = request.AnalysisResult;

                var analysis = await _context.SkinAnalysis
                    .FindAsync(new object[] { result.SkinAnalysisId }, cancellationToken);

                if (analysis == null)
                    throw new FluentValidation.ValidationException(new[]
                    {
                        new FluentValidation.Results.ValidationFailure(
                            "skinAnalysisId", "Analiza o podanym Id nie istnieje.")
                    });

                _context.AnalysisResult.Add(result);
                analysis.Status = Derma.Domain.AnalysisStatus.Completed;
                await _context.SaveChangesAsync(cancellationToken);

                await _hub.Clients.User(analysis.UserId.ToString())
                    .SendAsync("AnalysisUpdated",
                        new { analysisId = analysis.Id, status = (int)Derma.Domain.AnalysisStatus.Completed },
                        cancellationToken);

                return Unit.Value;
            }
        }

    }
}