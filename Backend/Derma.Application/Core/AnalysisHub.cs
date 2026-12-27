using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.SignalR;

namespace Derma.Application.Core
{
    [Authorize(AuthenticationSchemes = "Bearer")]
    public class AnalysisHub : Hub
    {
       
    }
}
