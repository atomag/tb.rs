program d3_cso_z_fortran_benchmark
   use iso_fortran_env, only : int64
   use omp_lib, only : omp_get_max_threads
   use mctc_env, only : wp
   use mctc_io, only : structure_type, new
   use dftd3, only : d3_model, d3_param, damping_param, cso_damping_param, z_damping_param, &
      & new_d3_model, new_cso_damping, new_z_damping, realspace_cutoff, get_dispersion
   implicit none

   integer :: unit, natoms, periodic_flag, iterations, samples, warmups
   integer :: sample, iteration, atom, row, column, argument_status
   integer(int64) :: started, finished, clock_rate
   integer, allocatable :: atomic_numbers(:)
   logical :: periodic(3)
   real(wp) :: lattice(3, 3), cutoff_cn, cutoff_two, cutoff_three
   real(wp), allocatable :: xyz(:, :), gradient(:, :), sigma(:, :), sample_ns(:)
   real(wp) :: energy, sink, warmup_sink, gradient_l2_sq, sigma_l2_sq, key
   integer :: position
   character(len=512) :: input_path
   character(len=32) :: argument, scheme, mode
   type(structure_type) :: molecule
   type(d3_model) :: model
   type(d3_param) :: input
   type(cso_damping_param) :: cso
   type(z_damping_param) :: z
   class(damping_param), allocatable :: parameter
   type(realspace_cutoff) :: cutoff

   call get_command_argument(1, input_path, status=argument_status)
   if (argument_status /= 0) error stop "missing input"
   call get_command_argument(2, scheme, status=argument_status)
   if (argument_status /= 0) error stop "missing scheme"
   scheme = trim(adjustl(scheme))
   if (scheme /= "cso" .and. scheme /= "z") error stop "invalid scheme"
   call get_command_argument(3, mode, status=argument_status)
   if (argument_status /= 0) error stop "missing mode"
   mode = trim(adjustl(mode))
   if (mode /= "energy" .and. mode /= "gradient") error stop "invalid mode"
   call get_command_argument(4, argument); read(argument, *) iterations
   call get_command_argument(5, argument); read(argument, *) samples
   call get_command_argument(6, argument); read(argument, *) warmups
   if (iterations <= 0 .or. samples <= 0 .or. warmups < 0) error stop "invalid counts"

   open(newunit=unit, file=trim(input_path), status="old", action="read")
   read(unit, *) natoms, periodic_flag
   read(unit, *) cutoff_cn, cutoff_two, cutoff_three
   read(unit, *) lattice
   if (natoms <= 0 .or. (periodic_flag /= 0 .and. periodic_flag /= 1)) error stop "bad input"
   allocate(atomic_numbers(natoms), xyz(3, natoms), gradient(3, natoms), sigma(3, 3))
   allocate(sample_ns(samples))
   do atom = 1, natoms
      read(unit, *) atomic_numbers(atom), xyz(1, atom), xyz(2, atom), xyz(3, atom)
   end do
   close(unit)

   if (periodic_flag == 1) then
      periodic(:) = .true.
      call new(molecule, atomic_numbers, xyz, lattice=lattice, periodic=periodic)
   else
      call new(molecule, atomic_numbers, xyz)
   end if
   call new_d3_model(model, molecule)
   if (scheme == "cso") then
      input = d3_param(s6=1.0_wp, s9=1.0_wp, a1=0.24_wp, a2=2.5_wp, &
         & rs6=0.0_wp, rs8=6.25_wp, alp=14.0_wp)
      call new_cso_damping(cso, input)
      allocate(parameter, source=cso)
   else
      input = d3_param(s6=1.0_wp, s8=1.0_wp, s9=1.0_wp, a1=200770.0_wp, alp=14.0_wp)
      call new_z_damping(z, input)
      allocate(parameter, source=z)
   end if
   cutoff = realspace_cutoff(cn=cutoff_cn, disp2=cutoff_two, disp3=cutoff_three)

   call evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
   warmup_sink = 0.0_wp
   do iteration = 1, warmups
      call evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
      warmup_sink = warmup_sink + sink_value(mode, energy, gradient, sigma)
   end do
   if (warmup_sink == huge(warmup_sink)) error stop "unreachable warmup sink"

   call system_clock(count_rate=clock_rate)
   sink = 0.0_wp
   do sample = 1, samples
      call system_clock(started)
      do iteration = 1, iterations
         call evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
         sink = sink + sink_value(mode, energy, gradient, sigma)
      end do
      call system_clock(finished)
      sample_ns(sample) = real(finished - started, wp) * 1.0e9_wp &
         / real(clock_rate, wp) / real(iterations, wp)
   end do

   do sample = 2, samples
      key = sample_ns(sample)
      position = sample - 1
      do while (position >= 1)
         if (sample_ns(position) <= key) exit
         sample_ns(position + 1) = sample_ns(position)
         position = position - 1
      end do
      sample_ns(position + 1) = key
   end do

   gradient_l2_sq = 0.0_wp
   sigma_l2_sq = 0.0_wp
   if (mode == "gradient") then
      gradient_l2_sq = sum(gradient * gradient)
      sigma_l2_sq = sum(sigma * sigma)
   end if
   write(*, '(a,",",a,",",a,6(",",i0),3(",",f0.6),4(",",es25.17))') &
      & "fortran", trim(scheme), trim(mode), natoms, periodic_flag, omp_get_max_threads(), &
      & iterations, samples, warmups, sample_ns((samples + 1) / 2), sample_ns(1), &
      & sample_ns(samples), energy, gradient_l2_sq, sigma_l2_sq, sink

contains

subroutine evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
   character(len=*), intent(in) :: mode
   type(structure_type), intent(in) :: molecule
   type(d3_model), intent(in) :: model
   class(damping_param), intent(in) :: parameter
   type(realspace_cutoff), intent(in) :: cutoff
   real(wp), intent(out) :: energy
   real(wp), intent(out) :: gradient(:, :), sigma(:, :)

   if (mode == "energy") then
      call get_dispersion(molecule, model, parameter, cutoff, energy)
      gradient(:, :) = 0.0_wp
      sigma(:, :) = 0.0_wp
   else
      call get_dispersion(molecule, model, parameter, cutoff, energy, gradient, sigma)
   end if
end subroutine evaluate

pure function sink_value(mode, energy, gradient, sigma) result(value)
   character(len=*), intent(in) :: mode
   real(wp), intent(in) :: energy
   real(wp), intent(in) :: gradient(:, :), sigma(:, :)
   real(wp) :: value

   value = energy
   if (mode == "gradient") value = value + gradient(1, 1) + sigma(1, 1)
end function sink_value

end program d3_cso_z_fortran_benchmark
