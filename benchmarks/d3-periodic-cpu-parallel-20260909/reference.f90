! SPDX-License-Identifier: LGPL-3.0-or-later
program periodic_reference
   use mctc_env, only : wp
   use mctc_io, only : structure_type, new
   use dftd3, only : d3_model, d3_param, damping_param, cso_damping_param, &
      & z_damping_param, new_d3_model, new_cso_damping, new_z_damping, &
      & realspace_cutoff, get_dispersion
   implicit none
   character(len=512) :: path
   character(len=16) :: scheme
   integer :: unit, n, periodic_flag, atom, row
   integer, allocatable :: numbers(:)
   real(wp), allocatable :: xyz(:, :), gradient(:, :)
   real(wp) :: lattice(3, 3), cuts(3), energy, sigma(3, 3)
   type(structure_type) :: mol
   type(d3_model) :: model
   type(d3_param) :: input
   type(cso_damping_param) :: cso
   type(z_damping_param) :: z
   class(damping_param), allocatable :: param
   type(realspace_cutoff) :: cutoff
   call get_command_argument(1, path)
   call get_command_argument(2, scheme)
   open(newunit=unit, file=trim(path), status='old', action='read')
   read(unit, *) n, periodic_flag
   if (n <= 0 .or. periodic_flag /= 1) error stop 'bulk input required'
   read(unit, *) cuts
   read(unit, *) lattice
   allocate(numbers(n), xyz(3, n), gradient(3, n))
   do atom = 1, n
      read(unit, *) numbers(atom), xyz(:, atom)
   end do
   close(unit)
   call new(mol, numbers, xyz, lattice=lattice, periodic=[.true., .true., .true.])
   call new_d3_model(model, mol)
   select case(trim(scheme))
   case('cso')
      input = d3_param(s6=1.0_wp, s9=1.0_wp, a1=0.24_wp, a2=2.5_wp, &
         & rs6=0.0_wp, rs8=6.25_wp, alp=14.0_wp)
      call new_cso_damping(cso, input)
      allocate(param, source=cso)
   case('z')
      input = d3_param(s6=1.0_wp, s8=1.0_wp, s9=1.0_wp, a1=200770.0_wp, alp=14.0_wp)
      call new_z_damping(z, input)
      allocate(param, source=z)
   case default
      error stop 'scheme must be cso or z'
   end select
   cutoff = realspace_cutoff(cn=cuts(1), disp2=cuts(2), disp3=cuts(3))
   call get_dispersion(mol, model, param, cutoff, energy, gradient, sigma)
   write(*, '(es26.17e3)') energy
   do atom = 1, n
      write(*, '(3es26.17e3)') gradient(:, atom)
   end do
   do row = 1, 3
      write(*, '(3es26.17e3)') sigma(row, :)
   end do
end program periodic_reference
