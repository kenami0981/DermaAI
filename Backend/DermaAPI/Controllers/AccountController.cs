using Derma.Application.Account;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using System.Security.Claims;
using Derma.API.Services;

namespace Derma.API.Controllers
{
    public class AccountController : BaseApiController
    {
        private readonly TokenBlacklist _blacklist;
        public AccountController(TokenBlacklist blacklist)
        {
            _blacklist = blacklist;
        }
        [Authorize(AuthenticationSchemes = "Bearer")]
        [HttpPost("logout")]
        public IActionResult Logout()
        {
            var jti = User.FindFirstValue("jti");
            var exp = User.FindFirstValue("exp");
            if (jti == null || exp == null) return BadRequest();

            _blacklist.Revoke(jti, DateTimeOffset.FromUnixTimeSeconds(long.Parse(exp)).UtcDateTime);
            return Ok();
        }
        [AllowAnonymous]
        [HttpPost("register")]
        public async Task<IActionResult> Register(AccountRegister.Command command)
        {
            var id = await Mediator.Send(command);
            return Ok(id);
        }
        [AllowAnonymous]
        [HttpPost("login")]
        public async Task<IActionResult> Login(AccountLogin.Command command)
        {
            var token = await Mediator.Send(command);

            if (token == null)
                return Unauthorized("Nieprawidłowy email lub hasło.");

            return Ok(new { token });
        }
    }
}